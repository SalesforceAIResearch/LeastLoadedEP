# Copyright (c) 2026 Salesforce AI Research Contributors / Midhat Nashar
# SPDX-License-Identifier: Apache-2.0
"""Deterministic CPU reference and GPU-resident LLEP planner for inference."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .native import (
    LLEP_MAX_FOREIGN_SLOTS,
    ExpertRoutePlanC,
    LlepInferenceNative,
    TopologyConfigC,
)


@dataclass
class CpuLlepPlan:
    world_size: int
    num_experts: int
    capacity_per_rank: int
    expert_total_load: List[int]
    home_tokens: List[int]
    rank_total_load: List[int]
    foreign_slots: Dict[int, List[Tuple[int, int, int, int, int]]]


def plan_llep_cpu_reference(
    per_rank_expert_counts: Sequence[Sequence[int]],
    *,
    num_foreign_slots: int = 8,
    min_spill_tokens: int = 128,
    capacity_factor: float = 1.10,
    neighbor_masks: Optional[Sequence[int]] = None,
    max_relay_hops: int = 1,
) -> CpuLlepPlan:
    """Bit-identical Python reference of ``csrc/llep_inference_kernels.cu:llep_plan_kernel``."""
    world = len(per_rank_expert_counts)
    num_experts = len(per_rank_expert_counts[0])
    num_foreign_slots = min(num_foreign_slots, LLEP_MAX_FOREIGN_SLOTS)
    exp_per_rank = (num_experts + world - 1) // max(world, 1)
    if neighbor_masks is None:
        masks = [(((1 << world) - 1) ^ (1 << r)) for r in range(world)]
    else:
        masks = [int(m) for m in neighbor_masks]

    expert_total = [sum(int(per_rank_expert_counts[r][e]) for r in range(world)) for e in range(num_experts)]
    total_routes = sum(expert_total)
    avg = (total_routes + world - 1) // max(world, 1)
    cap = max(1, int(float(avg) * float(capacity_factor)))

    home_tokens = [0] * num_experts
    rank_loads = [0] * world
    foreign_slots: Dict[int, List[Tuple[int, int, int, int, int]]] = {r: [] for r in range(world)}

    order = sorted(range(num_experts), key=lambda e: -expert_total[e])
    for e in order:
        load_e = expert_total[e]
        if load_e <= 0:
            continue
        home = e // exp_per_rank if exp_per_rank > 0 else 0
        room_home = max(0, cap - rank_loads[home])
        keep = min(load_e, room_home)
        rest = load_e - keep
        if 0 < rest < min_spill_tokens:
            keep += rest
            rest = 0
        home_tokens[e] = keep
        rank_loads[home] += keep
        cursor = keep
        first_helper = -1

        while rest > 0:
            if rest < min_spill_tokens:
                home_tokens[e] += rest
                rank_loads[home] += rest
                rest = 0
                break
            best_helper = -1
            best_parent = -1
            best_load = 1 << 60
            for h in range(world):
                if h == home or len(foreign_slots[h]) >= num_foreign_slots:
                    continue
                is_1hop = ((masks[home] >> h) & 1) != 0
                relay_parent = -1
                if not is_1hop:
                    if max_relay_hops < 2 or first_helper < 0:
                        continue
                    if ((masks[first_helper] >> h) & 1) == 0:
                        continue
                    relay_parent = first_helper
                if rank_loads[h] < best_load and rank_loads[h] < cap:
                    best_load = rank_loads[h]
                    best_helper = h
                    best_parent = relay_parent
            if best_helper < 0:
                home_tokens[e] += rest
                rank_loads[home] += rest
                rest = 0
                break
            room_h = cap - rank_loads[best_helper]
            chunk = min(rest, room_h)
            if chunk < min_spill_tokens and rest >= min_spill_tokens:
                chunk = min_spill_tokens if room_h >= min_spill_tokens else room_h
            if chunk <= 0:
                home_tokens[e] += rest
                rank_loads[home] += rest
                rest = 0
                break
            foreign_slots[best_helper].append((e, home, cursor, chunk, best_parent))
            rank_loads[best_helper] += chunk
            if first_helper < 0 and best_parent < 0:
                first_helper = best_helper
            cursor += chunk
            rest -= chunk

    return CpuLlepPlan(
        world_size=world,
        num_experts=num_experts,
        capacity_per_rank=cap,
        expert_total_load=expert_total,
        home_tokens=home_tokens,
        rank_total_load=rank_loads,
        foreign_slots=foreign_slots,
    )


class LLEPInferencePlanner:
    """Persistent GPU-resident LLEP planner with CUDA-Graph-safe static buffers."""

    def __init__(
        self,
        native: LlepInferenceNative,
        world_size: int,
        num_experts: int,
        num_foreign_slots: int = 8,
        min_spill_tokens: int = 128,
        capacity_factor: float = 1.10,
        topo: Optional[TopologyConfigC] = None,
    ) -> None:
        import torch

        self.native = native
        self.world_size = world_size
        self.num_experts = num_experts
        self.num_foreign_slots = min(num_foreign_slots, LLEP_MAX_FOREIGN_SLOTS)
        self.min_spill_tokens = min_spill_tokens
        self.capacity_factor = capacity_factor
        self.topo_c = topo if topo is not None else TopologyConfigC.full_mesh(world_size)
        self._epoch = 0

        self.count_tables = [
            torch.zeros((world_size, num_experts), dtype=torch.int32, device=f"cuda:{r}")
            for r in range(world_size)
        ]
        self.count_flags = [
            torch.zeros((world_size,), dtype=torch.int32, device=f"cuda:{r}")
            for r in range(world_size)
        ]
        self.table_ptrs = [
            torch.tensor([t.data_ptr() for t in self.count_tables], dtype=torch.int64, device=f"cuda:{r}")
            for r in range(world_size)
        ]
        self.flag_ptrs = [
            torch.tensor([f.data_ptr() for f in self.count_flags], dtype=torch.int64, device=f"cuda:{r}")
            for r in range(world_size)
        ]
        self.plan_bufs = [
            torch.zeros((ctypes.sizeof(ExpertRoutePlanC),), dtype=torch.uint8, device=f"cuda:{r}")
            for r in range(world_size)
        ]

    def next_epoch(self) -> int:
        self._epoch += 1
        return self._epoch

    def plan_on_gpus(
        self,
        local_counts_per_rank: Sequence[object],
        streams: Optional[Sequence[object]] = None,
        epoch_override: Optional[int] = None,
        sync: bool = True,
    ) -> int:
        import torch

        epoch = int(epoch_override) if epoch_override is not None else self.next_epoch()
        self._epoch = max(self._epoch, epoch)

        for r in range(self.world_size):
            st = streams[r] if streams is not None else None
            with torch.cuda.device(r):
                lc = local_counts_per_rank[r].to(dtype=torch.int32, device=f"cuda:{r}").contiguous()
                if st is not None:
                    st.wait_stream(torch.cuda.current_stream(r))
                    lc.record_stream(st)
                self.native.exchange_counts_p2p(
                    r, self.world_size, self.num_experts,
                    lc, self.table_ptrs[r], self.flag_ptrs[r], epoch, stream=st,
                )
        for r in range(self.world_size):
            st = streams[r] if streams is not None else None
            with torch.cuda.device(r):
                self.native.plan_gpu(
                    self.world_size, self.num_experts, self.num_foreign_slots,
                    self.min_spill_tokens, self.capacity_factor,
                    self.count_tables[r], self.count_flags[r], epoch,
                    self.topo_c, self.plan_bufs[r], stream=st,
                )
        if sync:
            for r in range(self.world_size):
                if streams is not None:
                    streams[r].synchronize()
                else:
                    torch.cuda.synchronize(r)
        return epoch

    def read_plan_cpu(self, rank: int = 0) -> ExpertRoutePlanC:
        return ExpertRoutePlanC.from_buffer_copy(self.plan_bufs[rank].cpu().numpy().tobytes())
