# Copyright (c) 2026 Salesforce AI Research Contributors / Midhat Nashar
# SPDX-License-Identifier: Apache-2.0
"""Option A Dual-Stream P2P 4-tensor Marlin uint4b8 MoE layer for LeastLoadedEP inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .foreign_slot_pool import MarlinSharedForeignSlotPool
from .native import LLEP_MAX_FOREIGN_SLOTS, LlepInferenceNative, TopologyConfigC
from .planner import LLEPInferencePlanner


def _import_vllm_marlin():
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        marlin_make_workspace_new,
    )
    from vllm.model_executor.layers.quantization.utils.marlin_utils_test import marlin_quantize
    from vllm.scalar_type import scalar_types
    return fused_marlin_moe, marlin_make_workspace_new, marlin_quantize, scalar_types


@dataclass
class MarlinExpertBank:
    w1_q: object
    w1_s: object
    w2_q: object
    w2_s: object
    hidden: int
    intermediate: int
    group_size: int = 128

    @property
    def num_experts(self) -> int:
        return int(self.w1_q.shape[0])

    @property
    def w1_q_bytes_per_expert(self) -> int:
        return int(self.w1_q[0].numel() * self.w1_q.element_size())

    @property
    def w1_s_bytes_per_expert(self) -> int:
        return int(self.w1_s[0].numel() * self.w1_s.element_size())

    @property
    def w2_q_bytes_per_expert(self) -> int:
        return int(self.w2_q[0].numel() * self.w2_q.element_size())

    @property
    def w2_s_bytes_per_expert(self) -> int:
        return int(self.w2_s[0].numel() * self.w2_s.element_size())

    @property
    def bytes_per_expert(self) -> int:
        return (
            self.w1_q_bytes_per_expert
            + self.w1_s_bytes_per_expert
            + self.w2_q_bytes_per_expert
            + self.w2_s_bytes_per_expert
        )


def quantize_experts_to_marlin_u4b8(w1_fp16, w2_fp16, group_size: int = 128) -> MarlinExpertBank:
    import torch

    _, _, marlin_quantize, scalar_types = _import_vllm_marlin()
    num_exp, two_i, hidden = w1_fp16.shape
    intermediate = two_i // 2
    assert w2_fp16.shape == (num_exp, hidden, intermediate)

    w1_q_l, w1_s_l, w2_q_l, w2_s_l = [], [], [], []
    for i in range(num_exp):
        _, q1, s1, _, _, _ = marlin_quantize(w1_fp16[i].t().contiguous(), scalar_types.uint4b8, group_size, False)
        _, q2, s2, _, _, _ = marlin_quantize(w2_fp16[i].t().contiguous(), scalar_types.uint4b8, group_size, False)
        w1_q_l.append(q1); w1_s_l.append(s1); w2_q_l.append(q2); w2_s_l.append(s2)

    return MarlinExpertBank(
        w1_q=torch.stack(w1_q_l).contiguous(),
        w1_s=torch.stack(w1_s_l).contiguous(),
        w2_q=torch.stack(w2_q_l).contiguous(),
        w2_s=torch.stack(w2_s_l).contiguous(),
        hidden=hidden,
        intermediate=intermediate,
        group_size=group_size,
    )


def run_marlin_expert_subset(
    hidden_states, w1_q, w1_s, w2_q, w2_s, topk_ids, topk_weights, workspace, global_num_experts: int
):
    import torch

    fused_marlin_moe, _, _, scalar_types = _import_vllm_marlin()
    if hidden_states.shape[0] == 0:
        return torch.zeros_like(hidden_states)
    return fused_marlin_moe(
        hidden_states=hidden_states,
        w1=w1_q, w2=w2_q,
        bias1=None, bias2=None,
        w1_scale=w1_s, w2_scale=w2_s,
        topk_weights=topk_weights, topk_ids=topk_ids,
        quant_type_id=scalar_types.uint4b8.id,
        global_num_experts=global_num_experts,
        expert_map=None,
        workspace=workspace,
        is_k_full=True,
    )


class OptionAMarlinBorrowingLayer:
    """Option A Dual-Stream P2P Marlin W4A16 weight borrowing driven by LLEPInferencePlanner."""

    def __init__(
        self,
        native: LlepInferenceNative,
        rank_banks: List[MarlinExpertBank],
        pools: List[MarlinSharedForeignSlotPool],
        *,
        min_spill_tokens: int = 128,
        capacity_factor: float = 1.05,
        topo: Optional[TopologyConfigC] = None,
    ) -> None:
        import torch

        _, marlin_make_workspace_new, _, _ = _import_vllm_marlin()
        self.native = native
        self.world_size = len(rank_banks)
        self.rank_banks = rank_banks
        self.pools = pools
        self.experts_per_rank = rank_banks[0].num_experts
        self.num_experts = self.world_size * self.experts_per_rank
        self.hidden = rank_banks[0].hidden
        self.intermediate = rank_banks[0].intermediate

        self.planner = LLEPInferencePlanner(
            native=native,
            world_size=self.world_size,
            num_experts=self.num_experts,
            num_foreign_slots=min(pools[0].num_slots, LLEP_MAX_FOREIGN_SLOTS),
            min_spill_tokens=min_spill_tokens,
            capacity_factor=capacity_factor,
            topo=topo,
        )
        self.comp_streams = [torch.cuda.Stream(device=f"cuda:{r}") for r in range(self.world_size)]
        self.copy_streams = [torch.cuda.Stream(device=f"cuda:{r}", priority=-1) for r in range(self.world_size)]
        self.workspaces = [marlin_make_workspace_new(torch.device(f"cuda:{r}"), 4) for r in range(self.world_size)]

        self.bank_peer_ptrs = []
        for b in range(pools[0].num_banks):
            w1q_p = [pools[r].w1_q_banks[b] for r in range(self.world_size)]
            w1s_p = [pools[r].w1_s_banks[b] for r in range(self.world_size)]
            w2q_p = [pools[r].w2_q_banks[b] for r in range(self.world_size)]
            w2s_p = [pools[r].w2_s_banks[b] for r in range(self.world_size)]
            fl_p = [pools[r].ready_flags_banks[b] for r in range(self.world_size)]
            self.bank_peer_ptrs.append({
                "w1_q": [torch.tensor([t.data_ptr() for t in w1q_p], dtype=torch.int64, device=f"cuda:{r}") for r in range(self.world_size)],
                "w1_s": [torch.tensor([t.data_ptr() for t in w1s_p], dtype=torch.int64, device=f"cuda:{r}") for r in range(self.world_size)],
                "w2_q": [torch.tensor([t.data_ptr() for t in w2q_p], dtype=torch.int64, device=f"cuda:{r}") for r in range(self.world_size)],
                "w2_s": [torch.tensor([t.data_ptr() for t in w2s_p], dtype=torch.int64, device=f"cuda:{r}") for r in range(self.world_size)],
                "flags": [torch.tensor([t.data_ptr() for t in fl_p], dtype=torch.int64, device=f"cuda:{r}") for r in range(self.world_size)],
            })
        self._bank_last_epoch = [0] * pools[0].num_banks

    def next_epoch(self) -> int:
        return self.planner.next_epoch()

    def forward_static_unbalanced(self, xs, topk_ids_list, topk_weights_list):
        import torch

        world, epr = self.world_size, self.experts_per_rank
        outs = [torch.zeros_like(xs[r]) for r in range(world)]
        flat_x, flat_eid, flat_w, flat_r, flat_t = [], [], [], [], []
        for r in range(world):
            t_r, top_k = topk_ids_list[r].shape
            flat_x.append(xs[r].unsqueeze(1).expand(t_r, top_k, self.hidden).reshape(-1, self.hidden).to("cuda:0"))
            flat_eid.append(topk_ids_list[r].reshape(-1).to("cuda:0"))
            flat_w.append(topk_weights_list[r].reshape(-1).to("cuda:0"))
            flat_r.append(torch.full((t_r * top_k,), r, dtype=torch.int64, device="cuda:0"))
            flat_t.append(torch.arange(t_r, dtype=torch.int64, device="cuda:0").repeat_interleave(top_k))
        all_x, all_eid, all_w, all_r, all_t = (
            torch.cat(flat_x, 0), torch.cat(flat_eid, 0), torch.cat(flat_w, 0),
            torch.cat(flat_r, 0), torch.cat(flat_t, 0),
        )
        rank_res = []
        for owner in range(world):
            lo, hi = owner * epr, (owner + 1) * epr
            m = (all_eid >= lo) & (all_eid < hi)
            if not bool(m.any()):
                rank_res.append((None, None, None))
                continue
            b = self.rank_banks[owner]
            with torch.cuda.device(owner):
                yo = run_marlin_expert_subset(
                    all_x[m].to(f"cuda:{owner}").contiguous(),
                    b.w1_q, b.w1_s, b.w2_q, b.w2_s,
                    (all_eid[m] - lo).to(torch.int32).unsqueeze(1).to(f"cuda:{owner}").contiguous(),
                    all_w[m].to(torch.float32).unsqueeze(1).to(f"cuda:{owner}").contiguous(),
                    self.workspaces[owner], epr,
                )
            rank_res.append((yo, all_r[m], all_t[m]))
        for r in range(world):
            torch.cuda.synchronize(r)
        for yo, ri, ti in rank_res:
            if yo is None:
                continue
            yc = yo.to("cuda:0")
            for dst in range(world):
                md = ri == dst
                if bool(md.any()):
                    outs[dst].index_add_(0, ti[md].to(f"cuda:{dst}"), yc[md].to(f"cuda:{dst}"))
        for r in range(world):
            torch.cuda.synchronize(r)
        return outs

    def prepare_dispatch_metadata(self, xs, topk_ids_list, topk_weights_list, layer_id: int = 0) -> dict:
        import torch

        world, epr = self.world_size, self.experts_per_rank
        local_counts = [
            torch.bincount(topk_ids_list[r].reshape(-1).to(torch.int64), minlength=self.num_experts).to(torch.int32)
            for r in range(world)
        ]
        epoch = self.planner.plan_on_gpus(local_counts, streams=self.comp_streams, sync=True)
        plan = self.planner.read_plan_cpu(0)
        bank_idx = self.pools[0].bank_index(layer_id)

        spill_map: Dict[int, List[Tuple[int, int, int, int]]] = {}
        for h in range(world):
            for s in range(plan.foreign_used[h]):
                spill_map.setdefault(int(plan.foreign_expert_id[h][s]), []).append(
                    (h, s, int(plan.foreign_token_offset[h][s]), int(plan.foreign_token_count[h][s]))
                )

        flat_x, flat_eid, flat_w, flat_r, flat_t = [], [], [], [], []
        for r in range(world):
            t_r, top_k = topk_ids_list[r].shape
            flat_x.append(xs[r].unsqueeze(1).expand(t_r, top_k, self.hidden).reshape(-1, self.hidden).to("cuda:0"))
            flat_eid.append(topk_ids_list[r].reshape(-1).to("cuda:0"))
            flat_w.append(topk_weights_list[r].reshape(-1).to("cuda:0"))
            flat_r.append(torch.full((t_r * top_k,), r, dtype=torch.int64, device="cuda:0"))
            flat_t.append(torch.arange(t_r, dtype=torch.int64, device="cuda:0").repeat_interleave(top_k))
        all_x, all_eid, all_w, all_r, all_t = (
            torch.cat(flat_x, 0), torch.cat(flat_eid, 0), torch.cat(flat_w, 0),
            torch.cat(flat_r, 0), torch.cat(flat_t, 0),
        )
        sort_idx = torch.argsort(all_eid, stable=True)
        counts_e = torch.bincount(all_eid[sort_idx].to(torch.int64), minlength=self.num_experts).tolist()
        offsets_e = [0]
        for c in counts_e[:-1]:
            offsets_e.append(offsets_e[-1] + c)

        nat_sl, nat_eid, for_sl, for_slot = ([[] for _ in range(world)] for _ in range(4))
        for e in range(self.num_experts):
            cnt = counts_e[e]
            if cnt == 0:
                continue
            base = offsets_e[e]
            keep = min(cnt, int(plan.home_tokens[e]))
            owner = e // epr
            if keep > 0:
                nat_sl[owner].append(sort_idx[base : base + keep])
                nat_eid[owner].append(torch.full((keep,), e - owner * epr, dtype=torch.int32, device="cuda:0"))
            cursor = keep
            for helper, slot_idx, _off, f_cnt in spill_map.get(e, []):
                take = min(cnt - cursor, f_cnt)
                if take <= 0:
                    continue
                for_sl[helper].append(sort_idx[base + cursor : base + cursor + take])
                for_slot[helper].append(torch.full((take,), slot_idx, dtype=torch.int32, device="cuda:0"))
                cursor += take

        per_rank = []
        for r in range(world):
            dev = f"cuda:{r}"
            if nat_sl[r]:
                idx_n = torch.cat(nat_sl[r])
                d_n = (all_x[idx_n].to(dev).contiguous(), torch.cat(nat_eid[r]).unsqueeze(1).to(dev).contiguous(),
                       all_w[idx_n].to(torch.float32).unsqueeze(1).to(dev).contiguous(), all_r[idx_n], all_t[idx_n])
            else:
                d_n = (torch.empty((0, self.hidden), dtype=xs[r].dtype, device=dev),
                       torch.empty((0, 1), dtype=torch.int32, device=dev),
                       torch.empty((0, 1), dtype=torch.float32, device=dev),
                       torch.empty((0,), dtype=torch.int64, device="cuda:0"),
                       torch.empty((0,), dtype=torch.int64, device="cuda:0"))
            if for_sl[r]:
                idx_f = torch.cat(for_sl[r])
                d_f = (all_x[idx_f].to(dev).contiguous(), torch.cat(for_slot[r]).unsqueeze(1).to(dev).contiguous(),
                       all_w[idx_f].to(torch.float32).unsqueeze(1).to(dev).contiguous(), all_r[idx_f], all_t[idx_f])
            else:
                d_f = (torch.empty((0, self.hidden), dtype=xs[r].dtype, device=dev),
                       torch.empty((0, 1), dtype=torch.int32, device=dev),
                       torch.empty((0, 1), dtype=torch.float32, device=dev),
                       torch.empty((0,), dtype=torch.int64, device="cuda:0"),
                       torch.empty((0,), dtype=torch.int64, device="cuda:0"))
            per_rank.append({
                "x_nat": d_n[0], "eid_nat": d_n[1], "w_nat": d_n[2], "r_nat": d_n[3], "t_nat": d_n[4],
                "x_for": d_f[0], "slot_for": d_f[1], "w_for": d_f[2], "r_for": d_f[3], "t_for": d_f[4],
            })
        for r in range(world):
            torch.cuda.synchronize(r)
        return {
            "epoch": epoch,
            "layer_id": layer_id,
            "bank_idx": bank_idx,
            "plan": plan,
            "per_rank": per_rank,
            "T_list": [int(x.shape[0]) for x in xs],
        }

    def execute_option_a_compute(
        self, prepared: dict, epoch_override: Optional[int] = None, include_combine: bool = True
    ):
        import torch

        world, epr = self.world_size, self.experts_per_rank
        bank_idx = prepared["bank_idx"]
        if epoch_override is not None:
            epoch = int(epoch_override)
            if epoch <= self._bank_last_epoch[bank_idx]:
                raise ValueError(
                    f"Non-monotonic epoch {epoch} <= bank {bank_idx} epoch {self._bank_last_epoch[bank_idx]}"
                )
            self.planner._epoch = max(self.planner._epoch, epoch)
        else:
            epoch = int(prepared["epoch"])
            if epoch <= self._bank_last_epoch[bank_idx]:
                epoch = self.next_epoch()
        self._bank_last_epoch[bank_idx] = epoch

        ptrs = self.bank_peer_ptrs[bank_idx]
        num_slots = self.pools[0].num_slots

        for r in range(world):
            with torch.cuda.device(r):
                cur = torch.cuda.current_stream(r)
                self.copy_streams[r].wait_stream(cur)
                self.comp_streams[r].wait_stream(cur)

        for r in range(world):
            b = self.rank_banks[r]
            with torch.cuda.device(r):
                self.native.push_marlin_expert_p2p(
                    r, self.planner.plan_bufs[r],
                    b.w1_q, b.w1_s, b.w2_q, b.w2_s,
                    ptrs["w1_q"][r], ptrs["w1_s"][r], ptrs["w2_q"][r], ptrs["w2_s"][r],
                    ptrs["flags"][r], epr,
                    b.w1_q_bytes_per_expert, b.w1_s_bytes_per_expert,
                    b.w2_q_bytes_per_expert, b.w2_s_bytes_per_expert,
                    epoch, stream=self.copy_streams[r],
                )

        y_nat_list = []
        for r in range(world):
            pr, b = prepared["per_rank"][r], self.rank_banks[r]
            with torch.cuda.device(r):
                with torch.cuda.stream(self.comp_streams[r]):
                    y_nat_list.append(run_marlin_expert_subset(
                        pr["x_nat"], b.w1_q, b.w1_s, b.w2_q, b.w2_s,
                        pr["eid_nat"], pr["w_nat"], self.workspaces[r], epr,
                    ))

        y_for_list = []
        for r in range(world):
            pr, pool = prepared["per_rank"][r], self.pools[r]
            with torch.cuda.device(r):
                with torch.cuda.stream(self.comp_streams[r]):
                    if pr["x_for"].shape[0] > 0:
                        self.native.wait_foreign_slot(
                            pool.ready_flags_banks[bank_idx], self.planner.plan_bufs[r], r, epoch,
                            stream=self.comp_streams[r],
                        )
                        y_for_list.append(run_marlin_expert_subset(
                            pr["x_for"],
                            pool.w1_q_banks[bank_idx], pool.w1_s_banks[bank_idx],
                            pool.w2_q_banks[bank_idx], pool.w2_s_banks[bank_idx],
                            pr["slot_for"], pr["w_for"], self.workspaces[r], num_slots,
                        ))
                    else:
                        y_for_list.append(torch.empty((0, self.hidden), dtype=pr["x_nat"].dtype, device=f"cuda:{r}"))

        for r in range(world):
            self.comp_streams[r].synchronize()
            self.copy_streams[r].synchronize()
        if not include_combine:
            return y_nat_list + y_for_list

        outs = [torch.zeros((prepared["T_list"][r], self.hidden), dtype=y_nat_list[r].dtype, device=f"cuda:{r}") for r in range(world)]
        for src in range(world):
            pr = prepared["per_rank"][src]
            for yp, ri, ti in ((y_nat_list[src], pr["r_nat"], pr["t_nat"]), (y_for_list[src], pr["r_for"], pr["t_for"])):
                if yp.shape[0] == 0:
                    continue
                yc = yp.to("cuda:0")
                for dst in range(world):
                    m = ri == dst
                    if bool(m.any()):
                        outs[dst].index_add_(0, ti[m].to(f"cuda:{dst}"), yc[m].to(f"cuda:{dst}"))
        for r in range(world):
            torch.cuda.synchronize(r)
        return outs

    def forward_option_a(self, xs, topk_ids_list, topk_weights_list, layer_id: int = 0):
        prepared = self.prepare_dispatch_metadata(xs, topk_ids_list, topk_weights_list, layer_id=layer_id)
        return self.execute_option_a_compute(prepared), prepared["plan"]
