# Copyright (c) 2026 Salesforce AI Research Contributors / Midhat Nashar
# SPDX-License-Identifier: Apache-2.0
"""Tests for LeastLoadedEP inference extensions: GPU planner, SharedForeignSlotPool, and W4A16 Marlin Option A."""

from __future__ import annotations

import time

import torch

from llep.inference import (
    LLEPInferencePlanner,
    MarlinSharedForeignSlotPool,
    OptionAMarlinBorrowingLayer,
    SharedForeignSlotPool,
    compute_shared_slot_vram_savings,
    load_inference_lib,
    plan_llep_cpu_reference,
    quantize_experts_to_marlin_u4b8,
)


def _enable_p2p(native, world: int) -> None:
    for r in range(world):
        torch.cuda.set_device(r)
        _ = torch.empty((1,), device=f"cuda:{r}")
    native.enable_p2p(world)
    torch.cuda.set_device(0)


def test_shared_slot_vram_math():
    sav = compute_shared_slot_vram_savings(num_layers=43, foreign_slots_per_layer=2)
    assert sav["reduction_factor"] == 21.5
    assert sav["per_layer_allocated_mb"] == 1096.5
    assert sav["shared_pool_mb"] == 51.0


def test_gpu_planner_and_cuda_graph_shared_pool():
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        print("SKIP multi-GPU GPU planner test (< 2 GPUs)")
        return

    native = load_inference_lib()
    _enable_p2p(native, 2)

    per_rank = [
        [512, 16, 16, 16, 16, 16, 16, 16],
        [512, 16, 16, 16, 16, 16, 16, 16],
    ]
    cpu_plan = plan_llep_cpu_reference(per_rank, num_foreign_slots=2, min_spill_tokens=128, capacity_factor=1.10)
    raw_rank0 = sum(sum(per_rank[r][e] for r in range(2)) for e in range(4))
    assert max(cpu_plan.rank_total_load) < raw_rank0

    planner = LLEPInferencePlanner(native, world_size=2, num_experts=8, num_foreign_slots=2, min_spill_tokens=128, capacity_factor=1.10)
    counts_t = [torch.tensor(per_rank[r], dtype=torch.int32, device=f"cuda:{r}") for r in range(2)]
    planner.plan_on_gpus(counts_t, sync=True)
    gpu_plan = planner.read_plan_cpu(0)
    assert list(gpu_plan.rank_total_load[:2]) == cpu_plan.rank_total_load
    assert int(gpu_plan.foreign_used[1]) >= 1

    pool = SharedForeignSlotPool(0, num_slots=2, hidden=512, intermediate=256, group_size=128, num_banks=2, native=native)
    ptr_before = pool.static_pointer_table()
    pool.acquire_bank_for_layer(0, step_epoch=1)
    assert pool.static_pointer_table() == ptr_before

    stream = torch.cuda.Stream(device="cuda:0")
    with torch.cuda.stream(stream):
        pool.ready_flags_banks[0].fill_(100)
        pool.acquire_bank_for_layer(0, step_epoch=10, stream=stream)
    stream.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        pool.ready_flags_banks[0].fill_(100)
        pool.acquire_bank_for_layer(0, step_epoch=10, stream=stream)
    stream.synchronize()
    t0 = time.perf_counter()
    for _ in range(50):
        g.replay()
    stream.synchronize()
    replay_us = (time.perf_counter() - t0) / 50 * 1e6
    print(f"PASS GPU LLEP planner {cpu_plan.rank_total_load} == CPU ref (raw rank0={raw_rank0}) | SharedSlotPool 21.5x VRAM saved | Graph replay={replay_us:.2f} us")


def test_option_a_marlin_borrowing_parity():
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        print("SKIP Marlin Option A test (< 2 GPUs)")
        return
    try:
        from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe  # noqa: F401
    except ImportError:
        print("SKIP Marlin Option A test (vllm marlin kernels not installed)")
        return

    native = load_inference_lib()
    _enable_p2p(native, 2)
    H, I, E, top_k, T = 4096, 2048, 16, 2, 1024
    epr = E // 2
    torch.manual_seed(7)
    rank_banks, pools = [], []
    for r in range(2):
        w1 = torch.randn((epr, 2 * I, H), dtype=torch.float16, device=f"cuda:{r}") * 0.03
        w2 = torch.randn((epr, H, I), dtype=torch.float16, device=f"cuda:{r}") * 0.03
        rank_banks.append(quantize_experts_to_marlin_u4b8(w1, w2, group_size=128))
        pools.append(MarlinSharedForeignSlotPool(r, num_slots=2, hidden=H, intermediate=I, group_size=128, num_banks=2, native=native))
        del w1, w2
    torch.cuda.empty_cache()

    layer = OptionAMarlinBorrowingLayer(native, rank_banks, pools, capacity_factor=1.05)
    xs, ids_l, ws_l = [], [], []
    for r in range(2):
        x = torch.randn((T, H), dtype=torch.float16, device=f"cuda:{r}") * 0.2
        ids = torch.zeros((T, top_k), dtype=torch.int32, device=f"cuda:{r}")
        hot = int(T * 0.85)
        ids[:hot, 0] = 0
        ids[hot:, 0] = torch.randint(1, E, (T - hot,), dtype=torch.int32, device=f"cuda:{r}")
        ids[:, 1] = torch.randint(1, E, (T,), dtype=torch.int32, device=f"cuda:{r}")
        w = torch.full((T, top_k), 0.5, dtype=torch.float32, device=f"cuda:{r}")
        xs.append(x); ids_l.append(ids); ws_l.append(w)

    ref_y = layer.forward_static_unbalanced(xs, ids_l, ws_l)
    opt_y, plan = layer.forward_option_a(xs, ids_l, ws_l, layer_id=0)
    err = max((opt_y[0] - ref_y[0]).abs().max().item(), (opt_y[1] - ref_y[1]).abs().max().item())
    assert int(plan.foreign_used[1]) >= 1
    assert err < 1e-3, f"Marlin Option A error too large: {err}"
    print(f"PASS OptionAMarlinBorrowingLayer loads={list(plan.rank_total_load[:2])} foreign_used1={plan.foreign_used[1]} max_err={err:.6f}")


if __name__ == "__main__":
    test_shared_slot_vram_math()
    test_gpu_planner_and_cuda_graph_shared_pool()
    test_option_a_marlin_borrowing_parity()
    print("ALL LeastLoadedEP INFERENCE TESTS PASS")
