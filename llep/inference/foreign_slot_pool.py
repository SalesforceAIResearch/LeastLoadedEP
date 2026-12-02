# Copyright (c) 2026 Salesforce AI Research Contributors / Midhat Nashar
# SPDX-License-Identifier: Apache-2.0
"""Cross-layer double-buffered foreign-slot weight pools (CUDA-Graph safe)."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

from .native import LLEP_MAX_FOREIGN_SLOTS, LlepInferenceNative


def compute_shared_slot_vram_savings(
    *,
    num_layers: int = 43,
    foreign_slots_per_layer: int = 2,
    hidden_size: int = 4096,
    intermediate_size: int = 2048,
    group_size: int = 128,
    bits_per_weight: int = 4,
    num_banks: int = 2,
) -> dict:
    """Compare per-layer allocated foreign slots vs cross-layer double-buffered pools."""
    w_q_bytes = (3 * hidden_size * intermediate_size * bits_per_weight) // 8
    w_sc_bytes = (3 * (hidden_size // group_size) * intermediate_size) * 2
    per_slot_bytes = w_q_bytes + w_sc_bytes * 2
    per_layer_mb = (num_layers * foreign_slots_per_layer * per_slot_bytes) / (1024.0 * 1024.0)
    shared_mb = (num_banks * foreign_slots_per_layer * per_slot_bytes) / (1024.0 * 1024.0)
    return {
        "per_slot_mb": round(per_slot_bytes / (1024.0 * 1024.0), 2),
        "per_layer_allocated_mb": round(per_layer_mb, 2),
        "shared_pool_mb": round(shared_mb, 2),
        "vram_saved_mb": round(per_layer_mb - shared_mb, 2),
        "reduction_factor": round(per_layer_mb / max(shared_mb, 1e-9), 2),
    }


def marlin_expert_shapes(hidden: int, intermediate: int, group_size: int = 128) -> dict:
    return {
        "w1_q": (hidden // 16, 4 * intermediate),
        "w1_s": (hidden // group_size, 2 * intermediate),
        "w2_q": (intermediate // 16, 2 * hidden),
        "w2_s": (intermediate // group_size, hidden),
    }


class SharedForeignSlotPool:
    """Double-buffered fixed-address pool reused across all MoE layers via ``layer_id % num_banks``."""

    def __init__(
        self,
        device_id: int,
        num_slots: int,
        hidden: int,
        intermediate: int,
        group_size: int = 128,
        num_banks: int = 2,
        native: Optional[LlepInferenceNative] = None,
    ) -> None:
        import torch

        assert num_banks >= 2
        assert 1 <= num_slots <= LLEP_MAX_FOREIGN_SLOTS
        self.device_id = device_id
        self.device = torch.device(f"cuda:{device_id}")
        self.num_slots = num_slots
        self.num_banks = num_banks
        self.hidden = hidden
        self.intermediate = intermediate
        self.group_size = group_size
        self.native = native

        w_bytes = (3 * hidden * intermediate) // 8
        n_groups = hidden // group_size
        sc_elems = 3 * n_groups * intermediate

        self.wq_banks = [torch.empty((num_slots, w_bytes), dtype=torch.int32, device=self.device) for _ in range(num_banks)]
        self.scales_banks = [torch.empty((num_slots, sc_elems), dtype=torch.float16, device=self.device) for _ in range(num_banks)]
        self.zeros_banks = [torch.empty((num_slots, sc_elems), dtype=torch.float16, device=self.device) for _ in range(num_banks)]
        self.ready_flags_banks = [torch.zeros((num_slots,), dtype=torch.int32, device=self.device) for _ in range(num_banks)]
        self.tile_counters_banks = [torch.zeros((1 + LLEP_MAX_FOREIGN_SLOTS,), dtype=torch.int32, device=self.device) for _ in range(num_banks)]
        self.last_epoch_per_bank: Dict[int, int] = {b: 0 for b in range(num_banks)}

    def bank_index(self, layer_id: int) -> int:
        return layer_id % self.num_banks

    def acquire_bank_for_layer(self, layer_id: int, step_epoch: int, stream=None) -> Tuple[int, dict]:
        b = self.bank_index(layer_id)
        prev_guard = self.last_epoch_per_bank[b]
        if self.native is not None and prev_guard > 0:
            self.native.prepare_shared_slot_bank(
                bank_ready_flags=self.ready_flags_banks[b],
                tile_work_counters=self.tile_counters_banks[b],
                num_slots=self.num_slots,
                prev_epoch_guard=prev_guard,
                stream=stream,
            )
        self.last_epoch_per_bank[b] = step_epoch
        return b, {
            "wq": self.wq_banks[b],
            "scales": self.scales_banks[b],
            "zeros": self.zeros_banks[b],
            "ready_flags": self.ready_flags_banks[b],
            "tile_counters": self.tile_counters_banks[b],
        }

    def static_pointer_table(self) -> Dict[int, Dict[str, int]]:
        return {
            b: {
                "wq": int(self.wq_banks[b].data_ptr()),
                "scales": int(self.scales_banks[b].data_ptr()),
                "zeros": int(self.zeros_banks[b].data_ptr()),
                "ready_flags": int(self.ready_flags_banks[b].data_ptr()),
            }
            for b in range(self.num_banks)
        }


class MarlinSharedForeignSlotPool:
    """Double-buffered static-address pool storing 4-tensor Marlin ``uint4b8`` experts."""

    def __init__(
        self,
        device_id: int,
        num_slots: int,
        hidden: int,
        intermediate: int,
        group_size: int = 128,
        num_banks: int = 2,
        native: Optional[LlepInferenceNative] = None,
    ) -> None:
        import torch

        assert num_banks >= 2
        assert 1 <= num_slots <= LLEP_MAX_FOREIGN_SLOTS
        self.device_id = device_id
        self.device = torch.device(f"cuda:{device_id}")
        self.num_slots = num_slots
        self.num_banks = num_banks
        self.hidden = hidden
        self.intermediate = intermediate
        self.group_size = group_size
        self.native = native

        shapes = marlin_expert_shapes(hidden, intermediate, group_size)
        self.w1_q_banks = [torch.empty((num_slots, *shapes["w1_q"]), dtype=torch.int32, device=self.device) for _ in range(num_banks)]
        self.w1_s_banks = [torch.empty((num_slots, *shapes["w1_s"]), dtype=torch.float16, device=self.device) for _ in range(num_banks)]
        self.w2_q_banks = [torch.empty((num_slots, *shapes["w2_q"]), dtype=torch.int32, device=self.device) for _ in range(num_banks)]
        self.w2_s_banks = [torch.empty((num_slots, *shapes["w2_s"]), dtype=torch.float16, device=self.device) for _ in range(num_banks)]
        self.ready_flags_banks = [torch.zeros((num_slots,), dtype=torch.int32, device=self.device) for _ in range(num_banks)]
        self.tile_counters_banks = [torch.zeros((1 + LLEP_MAX_FOREIGN_SLOTS,), dtype=torch.int32, device=self.device) for _ in range(num_banks)]
        self.last_epoch_per_bank: Dict[int, int] = {b: 0 for b in range(num_banks)}

    def bank_index(self, layer_id: int) -> int:
        return layer_id % self.num_banks

    def memory_footprint_bytes(self) -> int:
        total = 0
        for b in range(self.num_banks):
            for t in (
                self.w1_q_banks[b], self.w1_s_banks[b],
                self.w2_q_banks[b], self.w2_s_banks[b],
                self.ready_flags_banks[b], self.tile_counters_banks[b],
            ):
                total += int(t.numel() * t.element_size())
        return total
