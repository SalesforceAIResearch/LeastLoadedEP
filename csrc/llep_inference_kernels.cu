/*
 * Copyright (c) 2026 Salesforce AI Research Contributors / Midhat Nashar
 * SPDX-License-Identifier: Apache-2.0
 *
 * Self-contained inference CUDA kernels for LeastLoadedEP (sm_70+):
 *   1. On-GPU P2P count exchange and deterministic LLEP spill planner
 *   2. Cross-layer double-buffered SharedForeignSlotPool barrier & counter reset
 *   3. Option A dual-stream 4-tensor Marlin uint4b8 P2P weight push & .sys wait
 */

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#define LLEP_MAX_RANKS 8
#define LLEP_MAX_EXPERTS 512
#define LLEP_MAX_FOREIGN_SLOTS 8

extern "C" {

typedef struct alignas(16) {
  int32_t world_size;
  int32_t num_experts;
  int32_t num_foreign_slots;
  int32_t capacity_per_rank;
  int32_t min_spill_tokens;
  int32_t pad[3];

  int32_t expert_total_load[LLEP_MAX_EXPERTS];
  int32_t home_tokens[LLEP_MAX_EXPERTS];
  int32_t rank_total_load[LLEP_MAX_RANKS];

  int32_t foreign_used[LLEP_MAX_RANKS];
  int32_t foreign_expert_id[LLEP_MAX_RANKS][LLEP_MAX_FOREIGN_SLOTS];
  int32_t foreign_src_rank[LLEP_MAX_RANKS][LLEP_MAX_FOREIGN_SLOTS];
  int32_t foreign_token_offset[LLEP_MAX_RANKS][LLEP_MAX_FOREIGN_SLOTS];
  int32_t foreign_token_count[LLEP_MAX_RANKS][LLEP_MAX_FOREIGN_SLOTS];
  int32_t foreign_relay_parent[LLEP_MAX_RANKS][LLEP_MAX_FOREIGN_SLOTS];
} LlepiRoutePlan;

typedef struct alignas(16) {
  int32_t world_size;
  int32_t max_relay_hops;
  uint8_t neighbor_mask[LLEP_MAX_RANKS];
} LlepiTopologyConfig;

}  // extern "C"

namespace llep_inf {

__device__ __forceinline__ void st_release_sys_u32(uint32_t* ptr, uint32_t val) {
#if __CUDA_ARCH__ >= 700
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
  __threadfence_system();
  *reinterpret_cast<volatile uint32_t*>(ptr) = val;
#endif
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* ptr) {
  uint32_t val = 0;
#if __CUDA_ARCH__ >= 700
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
#else
  val = *reinterpret_cast<const volatile uint32_t*>(ptr);
  __threadfence_system();
#endif
  return val;
}

__device__ __forceinline__ bool spin_wait_ge_u32(
    const uint32_t* ptr,
    uint32_t target,
    uint64_t max_iters) {
  for (uint64_t it = 0; it < max_iters; ++it) {
    if (ld_acquire_sys_u32(ptr) >= target) {
      return true;
    }
#if __CUDA_ARCH__ >= 700
    __nanosleep(64);
#endif
  }
  return ld_acquire_sys_u32(ptr) >= target;
}

__device__ __forceinline__ void p2p_copy_bytes_block(
    void* __restrict__ dst,
    const void* __restrict__ src,
    size_t num_bytes) {
  const size_t num_vec4 = num_bytes / sizeof(int4);
  int4* __restrict__ dst4 = reinterpret_cast<int4*>(dst);
  const int4* __restrict__ src4 = reinterpret_cast<const int4*>(src);
  for (size_t i = threadIdx.x; i < num_vec4; i += blockDim.x) {
    dst4[i] = src4[i];
  }
  const size_t tail_start = num_vec4 * sizeof(int4);
  uint8_t* __restrict__ dst_b = reinterpret_cast<uint8_t*>(dst);
  const uint8_t* __restrict__ src_b = reinterpret_cast<const uint8_t*>(src);
  for (size_t i = tail_start + threadIdx.x; i < num_bytes; i += blockDim.x) {
    dst_b[i] = src_b[i];
  }
}

__global__ void exchange_counts_p2p_kernel(
    int32_t my_rank,
    int32_t world_size,
    int32_t num_experts,
    const int32_t* __restrict__ local_counts,
    int32_t* const* __restrict__ peer_count_tables,
    uint32_t* const* __restrict__ peer_count_flags,
    uint32_t epoch) {
  const int tid = static_cast<int>(threadIdx.x);
  for (int peer = 0; peer < world_size; ++peer) {
    int32_t* dst = peer_count_tables[peer] + static_cast<size_t>(my_rank) * num_experts;
    for (int e = tid; e < num_experts; e += static_cast<int>(blockDim.x)) {
      dst[e] = local_counts[e];
    }
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence_system();
    for (int peer = 0; peer < world_size; ++peer) {
      st_release_sys_u32(peer_count_flags[peer] + my_rank, epoch);
    }
  }
}

__global__ void llep_plan_kernel(
    int32_t world_size,
    int32_t num_experts,
    int32_t num_foreign_slots,
    int32_t min_spill_tokens,
    float capacity_factor,
    const int32_t* __restrict__ local_count_table,
    const uint32_t* __restrict__ local_count_flags,
    uint32_t epoch,
    const LlepiTopologyConfig topo,
    LlepiRoutePlan* __restrict__ plan) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;

  for (int r = 0; r < world_size; ++r) {
    spin_wait_ge_u32(local_count_flags + r, epoch, 50000000ULL);
  }

  plan->world_size = world_size;
  plan->num_experts = num_experts;
  plan->num_foreign_slots = num_foreign_slots;
  plan->min_spill_tokens = min_spill_tokens;

  int32_t total_routes = 0;
  int32_t order[LLEP_MAX_EXPERTS];
  for (int e = 0; e < num_experts; ++e) {
    int32_t sum_e = 0;
    for (int r = 0; r < world_size; ++r) {
      sum_e += local_count_table[r * num_experts + e];
    }
    plan->expert_total_load[e] = sum_e;
    plan->home_tokens[e] = 0;
    total_routes += sum_e;
    order[e] = e;
  }

  const int32_t avg = (total_routes + world_size - 1) / (world_size > 0 ? world_size : 1);
  int32_t cap = static_cast<int32_t>(static_cast<float>(avg) * capacity_factor);
  if (cap < 1) cap = 1;
  plan->capacity_per_rank = cap;

  for (int r = 0; r < world_size; ++r) {
    plan->rank_total_load[r] = 0;
    plan->foreign_used[r] = 0;
    for (int s = 0; s < LLEP_MAX_FOREIGN_SLOTS; ++s) {
      plan->foreign_expert_id[r][s] = -1;
      plan->foreign_src_rank[r][s] = -1;
      plan->foreign_token_offset[r][s] = 0;
      plan->foreign_token_count[r][s] = 0;
      plan->foreign_relay_parent[r][s] = -1;
    }
  }

  for (int i = 1; i < num_experts; ++i) {
    int key = order[i];
    int32_t key_load = plan->expert_total_load[key];
    int j = i - 1;
    while (j >= 0 && plan->expert_total_load[order[j]] < key_load) {
      order[j + 1] = order[j];
      --j;
    }
    order[j + 1] = key;
  }

  const int32_t exp_per_rank = (num_experts + world_size - 1) / (world_size > 0 ? world_size : 1);

  for (int idx = 0; idx < num_experts; ++idx) {
    const int e = order[idx];
    const int32_t load_e = plan->expert_total_load[e];
    if (load_e <= 0) continue;

    const int home = (exp_per_rank > 0) ? (e / exp_per_rank) : 0;
    const int32_t room_home = (cap > plan->rank_total_load[home]) ? (cap - plan->rank_total_load[home]) : 0;
    int32_t keep = (load_e < room_home) ? load_e : room_home;
    int32_t rest = load_e - keep;
    if (rest > 0 && rest < min_spill_tokens) {
      keep += rest;
      rest = 0;
    }

    plan->home_tokens[e] = keep;
    plan->rank_total_load[home] += keep;
    int32_t tok_cursor = keep;
    int first_helper = -1;

    while (rest > 0) {
      if (rest < min_spill_tokens) {
        plan->home_tokens[e] += rest;
        plan->rank_total_load[home] += rest;
        rest = 0;
        break;
      }

      int best_helper = -1;
      int best_parent = -1;
      int32_t best_load = 0x7fffffff;

      for (int h = 0; h < world_size; ++h) {
        if (h == home) continue;
        if (plan->foreign_used[h] >= num_foreign_slots) continue;
        const bool is_1hop = ((topo.neighbor_mask[home] >> h) & 1u) != 0;
        int relay_parent = -1;
        if (!is_1hop) {
          if (topo.max_relay_hops < 2 || first_helper < 0) continue;
          if (((topo.neighbor_mask[first_helper] >> h) & 1u) == 0) continue;
          relay_parent = first_helper;
        }
        if (plan->rank_total_load[h] < best_load && plan->rank_total_load[h] < cap) {
          best_load = plan->rank_total_load[h];
          best_helper = h;
          best_parent = relay_parent;
        }
      }

      if (best_helper < 0) {
        plan->home_tokens[e] += rest;
        plan->rank_total_load[home] += rest;
        rest = 0;
        break;
      }

      const int32_t room_h = cap - plan->rank_total_load[best_helper];
      int32_t chunk = (rest < room_h) ? rest : room_h;
      if (chunk < min_spill_tokens && rest >= min_spill_tokens) {
        chunk = (room_h >= min_spill_tokens) ? min_spill_tokens : room_h;
      }
      if (chunk <= 0) {
        plan->home_tokens[e] += rest;
        plan->rank_total_load[home] += rest;
        rest = 0;
        break;
      }

      const int slot = plan->foreign_used[best_helper];
      plan->foreign_used[best_helper] = slot + 1;
      plan->foreign_expert_id[best_helper][slot] = e;
      plan->foreign_src_rank[best_helper][slot] = home;
      plan->foreign_token_offset[best_helper][slot] = tok_cursor;
      plan->foreign_token_count[best_helper][slot] = chunk;
      plan->foreign_relay_parent[best_helper][slot] = best_parent;
      plan->rank_total_load[best_helper] += chunk;
      if (first_helper < 0 && best_parent < 0) {
        first_helper = best_helper;
      }
      tok_cursor += chunk;
      rest -= chunk;
    }
  }
}

__global__ void prepare_shared_slot_bank_kernel(
    uint32_t* __restrict__ bank_ready_flags,
    uint32_t* __restrict__ tile_work_counters,
    int32_t num_slots,
    uint32_t prev_epoch_guard) {
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < num_slots && prev_epoch_guard > 0) {
    spin_wait_ge_u32(bank_ready_flags + tid, prev_epoch_guard, 1000000ULL);
  }
  if (tid <= LLEP_MAX_FOREIGN_SLOTS) {
    tile_work_counters[tid] = 0u;
  }
}

__global__ void push_marlin_expert_p2p_kernel(
    int32_t my_rank,
    const LlepiRoutePlan* __restrict__ plan,
    const uint8_t* __restrict__ local_w1_q,
    const uint8_t* __restrict__ local_w1_s,
    const uint8_t* __restrict__ local_w2_q,
    const uint8_t* __restrict__ local_w2_s,
    uint8_t* const* __restrict__ peer_foreign_w1_q,
    uint8_t* const* __restrict__ peer_foreign_w1_s,
    uint8_t* const* __restrict__ peer_foreign_w2_q,
    uint8_t* const* __restrict__ peer_foreign_w2_s,
    uint32_t* const* __restrict__ peer_slot_ready_flags,
    int32_t experts_per_rank,
    size_t w1_q_bytes,
    size_t w1_s_bytes,
    size_t w2_q_bytes,
    size_t w2_s_bytes,
    uint32_t epoch) {
  const int world_size = plan->world_size;
  const int num_slots = plan->num_foreign_slots;
  const int total_pairs = world_size * num_slots;

  for (int p_idx = static_cast<int>(blockIdx.x); p_idx < total_pairs; p_idx += static_cast<int>(gridDim.x)) {
    const int dst_rank = p_idx / num_slots;
    const int slot = p_idx - dst_rank * num_slots;
    if (slot >= plan->foreign_used[dst_rank]) continue;
    if (plan->foreign_src_rank[dst_rank][slot] != my_rank) continue;
    if (plan->foreign_relay_parent[dst_rank][slot] >= 0) continue;

    const int32_t global_exp = plan->foreign_expert_id[dst_rank][slot];
    if (global_exp < 0) continue;
    const int32_t local_exp = global_exp - my_rank * experts_per_rank;
    if (local_exp < 0 || local_exp >= experts_per_rank) continue;

    p2p_copy_bytes_block(
        peer_foreign_w1_q[dst_rank] + static_cast<size_t>(slot) * w1_q_bytes,
        local_w1_q + static_cast<size_t>(local_exp) * w1_q_bytes,
        w1_q_bytes);
    p2p_copy_bytes_block(
        peer_foreign_w1_s[dst_rank] + static_cast<size_t>(slot) * w1_s_bytes,
        local_w1_s + static_cast<size_t>(local_exp) * w1_s_bytes,
        w1_s_bytes);
    p2p_copy_bytes_block(
        peer_foreign_w2_q[dst_rank] + static_cast<size_t>(slot) * w2_q_bytes,
        local_w2_q + static_cast<size_t>(local_exp) * w2_q_bytes,
        w2_q_bytes);
    p2p_copy_bytes_block(
        peer_foreign_w2_s[dst_rank] + static_cast<size_t>(slot) * w2_s_bytes,
        local_w2_s + static_cast<size_t>(local_exp) * w2_s_bytes,
        w2_s_bytes);
    __syncthreads();

    if (threadIdx.x == 0) {
      __threadfence_system();
      st_release_sys_u32(peer_slot_ready_flags[dst_rank] + slot, epoch);
    }
  }
}

__global__ void wait_foreign_slot_kernel(
    const uint32_t* __restrict__ local_slot_ready_flags,
    const LlepiRoutePlan* __restrict__ plan,
    int32_t my_rank,
    uint32_t epoch) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const int32_t used = plan->foreign_used[my_rank];
  for (int s = 0; s < used; ++s) {
    spin_wait_ge_u32(local_slot_ready_flags + s, epoch, 100000000ULL);
  }
}

}  // namespace llep_inf

extern "C" {

int32_t llep_enable_p2p(int32_t world_size) {
  int orig = 0;
  cudaGetDevice(&orig);
  for (int s = 0; s < world_size; ++s) {
    cudaSetDevice(s);
    for (int d = 0; d < world_size; ++d) {
      if (s == d) continue;
      int can = 0;
      if (cudaDeviceCanAccessPeer(&can, s, d) == cudaSuccess && can) {
        cudaError_t err = cudaDeviceEnablePeerAccess(d, 0);
        if (err == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
      }
    }
  }
  cudaSetDevice(orig);
  return 0;
}

int32_t llep_exchange_counts_p2p(
    int32_t my_rank,
    int32_t world_size,
    int32_t num_experts,
    const int32_t* local_counts,
    int32_t* const* peer_count_tables,
    uint32_t* const* peer_count_flags,
    uint32_t epoch,
    uintptr_t stream_handle) {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
  llep_inf::exchange_counts_p2p_kernel<<<1, 256, 0, stream>>>(
      my_rank, world_size, num_experts, local_counts,
      peer_count_tables, peer_count_flags, epoch);
  return static_cast<int32_t>(cudaGetLastError());
}

int32_t llep_plan_gpu(
    int32_t world_size,
    int32_t num_experts,
    int32_t num_foreign_slots,
    int32_t min_spill_tokens,
    float capacity_factor,
    const int32_t* local_count_table,
    const uint32_t* local_count_flags,
    uint32_t epoch,
    const LlepiTopologyConfig* topo,
    LlepiRoutePlan* plan_out,
    uintptr_t stream_handle) {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
  llep_inf::llep_plan_kernel<<<1, 32, 0, stream>>>(
      world_size, num_experts, num_foreign_slots, min_spill_tokens,
      capacity_factor, local_count_table, local_count_flags, epoch,
      *topo, plan_out);
  return static_cast<int32_t>(cudaGetLastError());
}

int32_t llep_prepare_shared_slot_bank(
    uint32_t* bank_ready_flags,
    uint32_t* tile_work_counters,
    int32_t num_slots,
    uint32_t prev_epoch_guard,
    uintptr_t stream_handle) {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
  llep_inf::prepare_shared_slot_bank_kernel<<<1, 32, 0, stream>>>(
      bank_ready_flags, tile_work_counters, num_slots, prev_epoch_guard);
  return static_cast<int32_t>(cudaGetLastError());
}

int32_t llep_push_marlin_expert_p2p(
    int32_t my_rank,
    const LlepiRoutePlan* plan,
    const void* local_w1_q,
    const void* local_w1_s,
    const void* local_w2_q,
    const void* local_w2_s,
    void* const* peer_foreign_w1_q,
    void* const* peer_foreign_w1_s,
    void* const* peer_foreign_w2_q,
    void* const* peer_foreign_w2_s,
    uint32_t* const* peer_slot_ready_flags,
    int32_t experts_per_rank,
    size_t w1_q_bytes,
    size_t w1_s_bytes,
    size_t w2_q_bytes,
    size_t w2_s_bytes,
    uint32_t epoch,
    int32_t grid_blocks,
    uintptr_t stream_handle) {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
  if (grid_blocks <= 0) grid_blocks = 32;
  llep_inf::push_marlin_expert_p2p_kernel<<<grid_blocks, 256, 0, stream>>>(
      my_rank, plan,
      reinterpret_cast<const uint8_t*>(local_w1_q),
      reinterpret_cast<const uint8_t*>(local_w1_s),
      reinterpret_cast<const uint8_t*>(local_w2_q),
      reinterpret_cast<const uint8_t*>(local_w2_s),
      reinterpret_cast<uint8_t* const*>(peer_foreign_w1_q),
      reinterpret_cast<uint8_t* const*>(peer_foreign_w1_s),
      reinterpret_cast<uint8_t* const*>(peer_foreign_w2_q),
      reinterpret_cast<uint8_t* const*>(peer_foreign_w2_s),
      peer_slot_ready_flags,
      experts_per_rank, w1_q_bytes, w1_s_bytes, w2_q_bytes, w2_s_bytes, epoch);
  return static_cast<int32_t>(cudaGetLastError());
}

int32_t llep_wait_foreign_slot(
    const uint32_t* local_slot_ready_flags,
    const LlepiRoutePlan* plan,
    int32_t my_rank,
    uint32_t epoch,
    uintptr_t stream_handle) {
  cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_handle);
  llep_inf::wait_foreign_slot_kernel<<<1, 32, 0, stream>>>(
      local_slot_ready_flags, plan, my_rank, epoch);
  return static_cast<int32_t>(cudaGetLastError());
}

}  // extern "C"
