# Copyright (c) 2026 Salesforce AI Research Contributors / Midhat Nashar
# SPDX-License-Identifier: Apache-2.0
"""Low-overhead inference runtime extensions for LeastLoadedEP."""

from .foreign_slot_pool import (
    MarlinSharedForeignSlotPool,
    SharedForeignSlotPool,
    compute_shared_slot_vram_savings,
)
from .native import (
    LLEP_MAX_EXPERTS,
    LLEP_MAX_FOREIGN_SLOTS,
    LLEP_MAX_RANKS,
    ExpertRoutePlanC,
    LlepInferenceNative,
    TopologyConfigC,
    load_inference_lib,
)
from .option_a_marlin import (
    MarlinExpertBank,
    OptionAMarlinBorrowingLayer,
    quantize_experts_to_marlin_u4b8,
)
from .planner import (
    CpuLlepPlan,
    LLEPInferencePlanner,
    plan_llep_cpu_reference,
)

__all__ = [
    "CpuLlepPlan",
    "ExpertRoutePlanC",
    "LLEPInferencePlanner",
    "LLEP_MAX_EXPERTS",
    "LLEP_MAX_FOREIGN_SLOTS",
    "LLEP_MAX_RANKS",
    "LlepInferenceNative",
    "MarlinExpertBank",
    "MarlinSharedForeignSlotPool",
    "OptionAMarlinBorrowingLayer",
    "SharedForeignSlotPool",
    "TopologyConfigC",
    "compute_shared_slot_vram_savings",
    "load_inference_lib",
    "plan_llep_cpu_reference",
    "quantize_experts_to_marlin_u4b8",
]
