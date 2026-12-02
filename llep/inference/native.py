# Copyright (c) 2026 Salesforce AI Research Contributors / Midhat Nashar
# SPDX-License-Identifier: Apache-2.0
"""ctypes loader and ABI definitions for csrc/libllep_inference.so."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional

LLEP_MAX_RANKS = 8
LLEP_MAX_EXPERTS = 512
LLEP_MAX_FOREIGN_SLOTS = 8


class ExpertRoutePlanC(ctypes.Structure):
    _fields_ = [
        ("world_size", ctypes.c_int32),
        ("num_experts", ctypes.c_int32),
        ("num_foreign_slots", ctypes.c_int32),
        ("capacity_per_rank", ctypes.c_int32),
        ("min_spill_tokens", ctypes.c_int32),
        ("pad", ctypes.c_int32 * 3),
        ("expert_total_load", ctypes.c_int32 * LLEP_MAX_EXPERTS),
        ("home_tokens", ctypes.c_int32 * LLEP_MAX_EXPERTS),
        ("rank_total_load", ctypes.c_int32 * LLEP_MAX_RANKS),
        ("foreign_used", ctypes.c_int32 * LLEP_MAX_RANKS),
        ("foreign_expert_id", (ctypes.c_int32 * LLEP_MAX_FOREIGN_SLOTS) * LLEP_MAX_RANKS),
        ("foreign_src_rank", (ctypes.c_int32 * LLEP_MAX_FOREIGN_SLOTS) * LLEP_MAX_RANKS),
        ("foreign_token_offset", (ctypes.c_int32 * LLEP_MAX_FOREIGN_SLOTS) * LLEP_MAX_RANKS),
        ("foreign_token_count", (ctypes.c_int32 * LLEP_MAX_FOREIGN_SLOTS) * LLEP_MAX_RANKS),
        ("foreign_relay_parent", (ctypes.c_int32 * LLEP_MAX_FOREIGN_SLOTS) * LLEP_MAX_RANKS),
    ]


class TopologyConfigC(ctypes.Structure):
    _fields_ = [
        ("world_size", ctypes.c_int32),
        ("max_relay_hops", ctypes.c_int32),
        ("neighbor_mask", ctypes.c_uint8 * LLEP_MAX_RANKS),
    ]

    @classmethod
    def full_mesh(cls, world_size: int, max_relay_hops: int = 1) -> "TopologyConfigC":
        cfg = cls(world_size=world_size, max_relay_hops=max_relay_hops)
        for r in range(world_size):
            mask = ((1 << world_size) - 1) ^ (1 << r)
            cfg.neighbor_mask[r] = mask & 0xFF
        return cfg


def _ptr(tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(int(tensor.data_ptr()))


def _stream_handle(stream=None) -> int:
    if stream is None:
        return 0
    if hasattr(stream, "cuda_stream"):
        return int(stream.cuda_stream)
    return int(stream)


def _check_rc(rc: int, fn_name: str) -> None:
    if rc != 0:
        raise RuntimeError(f"{fn_name} failed with CUDA error code {rc}")


class LlepInferenceNative:
    """Thin ctypes wrapper around ``libllep_inference.so``."""

    def __init__(self, lib_path: Path) -> None:
        self.lib_path = lib_path
        lib = ctypes.CDLL(str(lib_path))
        self._lib = lib

        lib.llep_enable_p2p.argtypes = [ctypes.c_int32]
        lib.llep_enable_p2p.restype = ctypes.c_int32

        lib.llep_exchange_counts_p2p.argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_uint32, ctypes.c_uint64,
        ]
        lib.llep_exchange_counts_p2p.restype = ctypes.c_int32

        lib.llep_plan_gpu.argtypes = [
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
            ctypes.POINTER(TopologyConfigC), ctypes.c_void_p, ctypes.c_uint64,
        ]
        lib.llep_plan_gpu.restype = ctypes.c_int32

        lib.llep_prepare_shared_slot_bank.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint64,
        ]
        lib.llep_prepare_shared_slot_bank.restype = ctypes.c_int32

        lib.llep_push_marlin_expert_p2p.argtypes = [
            ctypes.c_int32, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int32,
            ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint64,
        ]
        lib.llep_push_marlin_expert_p2p.restype = ctypes.c_int32

        lib.llep_wait_foreign_slot.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint64,
        ]
        lib.llep_wait_foreign_slot.restype = ctypes.c_int32

    def enable_p2p(self, world_size: int) -> None:
        rc = self._lib.llep_enable_p2p(world_size)
        _check_rc(rc, "llep_enable_p2p")

    def exchange_counts_p2p(
        self,
        my_rank: int,
        world_size: int,
        num_experts: int,
        local_counts,
        peer_count_tables,
        peer_count_flags,
        epoch: int,
        stream=None,
    ) -> None:
        rc = self._lib.llep_exchange_counts_p2p(
            my_rank, world_size, num_experts,
            _ptr(local_counts), _ptr(peer_count_tables), _ptr(peer_count_flags),
            epoch, _stream_handle(stream),
        )
        _check_rc(rc, "llep_exchange_counts_p2p")

    def plan_gpu(
        self,
        world_size: int,
        num_experts: int,
        num_foreign_slots: int,
        min_spill_tokens: int,
        capacity_factor: float,
        local_count_table,
        local_count_flags,
        epoch: int,
        topo_c: TopologyConfigC,
        plan_buf,
        stream=None,
    ) -> None:
        rc = self._lib.llep_plan_gpu(
            world_size, num_experts, num_foreign_slots, min_spill_tokens, capacity_factor,
            _ptr(local_count_table), _ptr(local_count_flags), epoch,
            ctypes.byref(topo_c), _ptr(plan_buf), _stream_handle(stream),
        )
        _check_rc(rc, "llep_plan_gpu")

    def prepare_shared_slot_bank(
        self,
        bank_ready_flags,
        tile_work_counters,
        num_slots: int,
        prev_epoch_guard: int,
        stream=None,
    ) -> None:
        rc = self._lib.llep_prepare_shared_slot_bank(
            _ptr(bank_ready_flags), _ptr(tile_work_counters), num_slots, prev_epoch_guard,
            _stream_handle(stream),
        )
        _check_rc(rc, "llep_prepare_shared_slot_bank")

    def push_marlin_expert_p2p(
        self,
        my_rank: int,
        plan_buf,
        local_w1_q,
        local_w1_s,
        local_w2_q,
        local_w2_s,
        peer_foreign_w1_q,
        peer_foreign_w1_s,
        peer_foreign_w2_q,
        peer_foreign_w2_s,
        peer_slot_ready_flags,
        experts_per_rank: int,
        w1_q_bytes: int,
        w1_s_bytes: int,
        w2_q_bytes: int,
        w2_s_bytes: int,
        epoch: int,
        grid_blocks: int = 32,
        stream=None,
    ) -> None:
        rc = self._lib.llep_push_marlin_expert_p2p(
            my_rank, _ptr(plan_buf),
            _ptr(local_w1_q), _ptr(local_w1_s), _ptr(local_w2_q), _ptr(local_w2_s),
            _ptr(peer_foreign_w1_q), _ptr(peer_foreign_w1_s),
            _ptr(peer_foreign_w2_q), _ptr(peer_foreign_w2_s),
            _ptr(peer_slot_ready_flags),
            experts_per_rank, w1_q_bytes, w1_s_bytes, w2_q_bytes, w2_s_bytes,
            epoch, grid_blocks, _stream_handle(stream),
        )
        _check_rc(rc, "llep_push_marlin_expert_p2p")

    def wait_foreign_slot(
        self,
        local_slot_ready_flags,
        plan_buf,
        my_rank: int,
        epoch: int,
        stream=None,
    ) -> None:
        rc = self._lib.llep_wait_foreign_slot(
            _ptr(local_slot_ready_flags), _ptr(plan_buf), my_rank, epoch, _stream_handle(stream),
        )
        _check_rc(rc, "llep_wait_foreign_slot")


def load_inference_lib(lib_path: Optional[str | Path] = None) -> LlepInferenceNative:
    candidates = []
    if lib_path:
        candidates.append(Path(lib_path))
    env_p = os.environ.get("LLEP_INFERENCE_LIB")
    if env_p:
        candidates.append(Path(env_p))
    root = Path(__file__).resolve().parents[2]
    candidates.append(root / "csrc" / "libllep_inference.so")

    for p in candidates:
        if p.is_file():
            return LlepInferenceNative(p)
    raise FileNotFoundError(
        "libllep_inference.so not found. Build it first via `make -C csrc`."
    )
