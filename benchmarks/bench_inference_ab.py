# Copyright (c) 2026 Salesforce AI Research Contributors / Midhat Nashar
# SPDX-License-Identifier: Apache-2.0
"""Reproducible A/B benchmark for LeastLoadedEP inference extensions vs upstream CPU LPT."""

from __future__ import annotations

import time

import torch

from llep.gpt_oss_llep import compute_llep_lpt_plan
from llep.inference import (
    LLEPInferencePlanner,
    MarlinSharedForeignSlotPool,
    OptionAMarlinBorrowingLayer,
    compute_shared_slot_vram_savings,
    load_inference_lib,
    quantize_experts_to_marlin_u4b8,
)
from llep.inference.option_a_marlin import run_marlin_expert_subset


def _enable_p2p(native, world: int) -> None:
    for r in range(world):
        torch.cuda.set_device(r)
        _ = torch.empty((1,), device=f"cuda:{r}")
    native.enable_p2p(world)
    torch.cuda.set_device(0)


def bench_ms(fn, warmup: int = 3, iters: int = 10, devs=(0, 1)) -> float:
    for _ in range(warmup):
        fn()
    for d in devs:
        torch.cuda.synchronize(d)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    for d in devs:
        torch.cuda.synchronize(d)
    return (time.perf_counter() - t0) / iters * 1000.0


def main() -> int:
    native = load_inference_lib()
    _enable_p2p(native, 2)

    print("=== A/B 1: Upstream CPU compute_llep_lpt_plan vs On-GPU LLEPInferencePlanner ===")
    counts = torch.tensor(
        [10000, 180, 160, 150, 140, 130, 120, 110, 120, 120, 120, 120, 120, 120, 120, 120],
        dtype=torch.int64,
    )
    _ = compute_llep_lpt_plan(counts, ep_size=2, ep_rank=0, num_local_experts=8, max_tokens_factor=1.05, min_tokens_per_gemm=128)
    t0 = time.perf_counter()
    for _ in range(100):
        cpu_lpt = compute_llep_lpt_plan(counts, ep_size=2, ep_rank=0, num_local_experts=8, max_tokens_factor=1.05, min_tokens_per_gemm=128)
    cpu_us = (time.perf_counter() - t0) / 100 * 1e6

    planner = LLEPInferencePlanner(native, world_size=2, num_experts=16, num_foreign_slots=2, min_spill_tokens=128, capacity_factor=1.05)
    streams = [torch.cuda.Stream(device=f"cuda:{r}") for r in range(2)]
    c0 = (counts // 2).to(dtype=torch.int32, device="cuda:0")
    c1 = (counts - counts // 2).to(dtype=torch.int32, device="cuda:1")
    for _ in range(5):
        planner.plan_on_gpus([c0, c1], streams=streams, sync=True)
    t0 = time.perf_counter()
    for _ in range(50):
        planner.plan_on_gpus([c0, c1], streams=streams, sync=True)
    gpu_us = (time.perf_counter() - t0) / 50 * 1e6
    g_plan = planner.read_plan_cpu(0)
    print(f"  Upstream CPU LPT loads={cpu_lpt.gpu_loads.tolist()} time={cpu_us:.1f} us")
    print(f"  GPU P2P+LLEP loads={list(g_plan.rank_total_load[:2])} time={gpu_us:.1f} us ({cpu_us/gpu_us:.2f}x faster, 0 CPU barrier)")

    print("\n=== A/B 2: Per-Layer Foreign Buffers vs SharedForeignSlotPool (43 Layers, 2 slots/L) ===")
    sav = compute_shared_slot_vram_savings(num_layers=43, foreign_slots_per_layer=2)
    print(f"  Per-layer VRAM={sav['per_layer_allocated_mb']:.1f} MB vs SharedPool={sav['shared_pool_mb']:.1f} MB ({sav['reduction_factor']:.1f}x reduction)")

    print("\n=== A/B 3: Static Unbalanced Marlin vs OptionAMarlinBorrowingLayer (2x V100-SXM2 NV6) ===")
    for H, I, T_per_gpu in [(4096, 2048, 2048), (4096, 2048, 4096), (5120, 2304, 2048), (5120, 2304, 4096)]:
        E, epr, top_k = 16, 8, 2
        torch.manual_seed(42)
        rank_banks, pools = [], []
        for r in range(2):
            w1 = torch.randn((epr, 2 * I, H), dtype=torch.float16, device=f"cuda:{r}") * 0.03
            w2 = torch.randn((epr, H, I), dtype=torch.float16, device=f"cuda:{r}") * 0.03
            rank_banks.append(quantize_experts_to_marlin_u4b8(w1, w2, group_size=128))
            pools.append(MarlinSharedForeignSlotPool(r, 2, H, I, group_size=128, num_banks=2, native=native))
            del w1, w2
        torch.cuda.empty_cache()

        layer = OptionAMarlinBorrowingLayer(native, rank_banks, pools, capacity_factor=1.05)
        xs, ids_l, ws_l = [], [], []
        for r in range(2):
            x = torch.randn((T_per_gpu, H), dtype=torch.float16, device=f"cuda:{r}") * 0.2
            ids = torch.zeros((T_per_gpu, top_k), dtype=torch.int32, device=f"cuda:{r}")
            hot = int(T_per_gpu * 0.85)
            ids[:hot, 0] = 0
            ids[hot:, 0] = torch.randint(1, E, (T_per_gpu - hot,), dtype=torch.int32, device=f"cuda:{r}")
            ids[:, 1] = torch.randint(1, E, (T_per_gpu,), dtype=torch.int32, device=f"cuda:{r}")
            w = torch.full((T_per_gpu, top_k), 0.5, dtype=torch.float32, device=f"cuda:{r}")
            xs.append(x); ids_l.append(ids); ws_l.append(w)

        prep = layer.prepare_dispatch_metadata(xs, ids_l, ws_l, layer_id=0)
        p = prep["plan"]
        unbal = [sum(p.expert_total_load[:epr]), sum(p.expert_total_load[epr:E])]
        bal = list(p.rank_total_load[:2])

        flat_x_u = torch.cat([xs[r].unsqueeze(1).expand(T_per_gpu, top_k, H).reshape(-1, H).to("cuda:0") for r in range(2)], 0)
        flat_e_u = torch.cat([ids_l[r].reshape(-1).to("cuda:0") for r in range(2)], 0)
        flat_w_u = torch.cat([ws_l[r].reshape(-1).to("cuda:0") for r in range(2)], 0)
        u_buckets = []
        for owner in range(2):
            m = (flat_e_u >= owner * epr) & (flat_e_u < (owner + 1) * epr)
            u_buckets.append((
                flat_x_u[m].to(f"cuda:{owner}").contiguous(),
                (flat_e_u[m] - owner * epr).to(torch.int32).unsqueeze(1).to(f"cuda:{owner}").contiguous(),
                flat_w_u[m].to(torch.float32).unsqueeze(1).to(f"cuda:{owner}").contiguous(),
            ))
        torch.cuda.synchronize(0); torch.cuda.synchronize(1)

        def _unbal_kern():
            ys = []
            for owner in range(2):
                xb, eb, wb = u_buckets[owner]
                b = layer.rank_banks[owner]
                with torch.cuda.device(owner):
                    with torch.cuda.stream(layer.comp_streams[owner]):
                        ys.append(run_marlin_expert_subset(xb, b.w1_q, b.w1_s, b.w2_q, b.w2_s, eb, wb, layer.workspaces[owner], epr))
            for r in range(2):
                layer.comp_streams[r].synchronize()
            return ys

        ref_y = layer.forward_static_unbalanced(xs, ids_l, ws_l)
        opt_y, _ = layer.forward_option_a(xs, ids_l, ws_l, layer_id=0)
        err = max((opt_y[0] - ref_y[0]).abs().max().item(), (opt_y[1] - ref_y[1]).abs().max().item())
        assert err < 1e-3

        unbal_k = bench_ms(_unbal_kern, warmup=2, iters=8)
        opt_k = bench_ms(lambda: layer.execute_option_a_compute(prep, epoch_override=layer.next_epoch(), include_combine=False), warmup=2, iters=8)
        unbal_e = bench_ms(lambda: layer.forward_static_unbalanced(xs, ids_l, ws_l), warmup=2, iters=8)
        opt_e = bench_ms(lambda: layer.forward_option_a(xs, ids_l, ws_l, layer_id=0), warmup=2, iters=8)
        print(f"  H={H} I={I} T={T_per_gpu}/gpu: loads {unbal}->{bal} | Kern={unbal_k:.2f}ms vs OptA={opt_k:.2f}ms ({unbal_k/opt_k:.2f}x) | E2E={unbal_e:.2f}ms vs OptA={opt_e:.2f}ms ({unbal_e/opt_e:.2f}x) | err={err:.5f}")
        del layer, rank_banks, pools
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
