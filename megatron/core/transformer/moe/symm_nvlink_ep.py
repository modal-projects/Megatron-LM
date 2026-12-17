"""Intra-node NVLink SymmetricMemory fused MoE token dispatch & combine for Megatron-LM.

Supports optional per-token adapter slot-ID transport (both fused inside forward token
dispatch via ``set_pending_symm_slot_ids`` and post-dispatch via ``symm_dispatch_slot_ids``)
so routed-expert Multi-LoRA can map expert-major rows cleanly without stale all-to-all
permutation metadata.
"""

from __future__ import annotations

import hashlib
import importlib.util
import logging
import os
from dataclasses import dataclass
from typing import Optional

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

try:
    import torch.distributed._symmetric_memory as symm_mem

    HAVE_SYMM_MEM = True
except ImportError:
    symm_mem = None
    HAVE_SYMM_MEM = False

_NUM_CNT_SLOTS = 2
_NUM_X_SLOTS = 3
_NUM_SLOT_SLOTS = 3
_NUM_COMB_SLOTS = 2
_NUM_BARRIER_SLOTS = 32


_CUDA_SRC = r"""
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <cstdint>

__global__ void symm_barrier_kernel(
    uint64_t* __restrict__ signal_pad_ptrs,
    int slot,
    int rank,
    int world_size,
    bool rel,
    bool acq
) {
    int tid = threadIdx.x;
    if (tid < world_size) {
        uint32_t* rem_pad = reinterpret_cast<uint32_t*>(signal_pad_ptrs[tid]);
        uint32_t* loc_pad = reinterpret_cast<uint32_t*>(signal_pad_ptrs[rank]);
        uint32_t* send_addr = rem_pad + slot * world_size + rank;
        uint32_t* wait_addr = loc_pad + slot * world_size + tid;
        uint32_t old;
        if (rel) {
            do {
                asm volatile("atom.global.release.sys.cas.b32 %0, [%1], 0, 1;"
                             : "=r"(old) : "l"(send_addr) : "memory");
            } while (old != 0);
        } else {
            do {
                asm volatile("atom.global.relaxed.sys.cas.b32 %0, [%1], 0, 1;"
                             : "=r"(old) : "l"(send_addr) : "memory");
            } while (old != 0);
        }
        if (acq) {
            do {
                asm volatile("atom.global.sys.acquire.cas.b32 %0, [%1], 1, 0;"
                             : "=r"(old) : "l"(wait_addr) : "memory");
            } while (old != 1);
        } else {
            do {
                asm volatile("atom.global.sys.relaxed.cas.b32 %0, [%1], 1, 0;"
                             : "=r"(old) : "l"(wait_addr) : "memory");
            } while (old != 1);
        }
    }
}

// Push [E + 1] int32 (local_counts + T*K) to every peer's symm_counts[rank, :] without NCCL.
__global__ void symm_exchange_counts_kernel(
    const int32_t* __restrict__ local_counts,
    int32_t local_tk,
    const uint64_t* __restrict__ peer_cnt_ptrs,
    int E,
    int row_stride,
    int rank,
    int world_size
) {
    int count = E + 1;
    int idx = threadIdx.x;
    for (int i = idx; i < count; i += blockDim.x) {
        int32_t val = (i < E) ? local_counts[i] : local_tk;
        int col = (i < E) ? i : (row_stride - 1);
        for (int r = 0; r < world_size; ++r) {
            int32_t* dst = reinterpret_cast<int32_t*>(peer_cnt_ptrs[r]);
            dst[rank * row_stride + col] = val;
        }
    }
    __threadfence_system();
}

// Convert bool routing_map [T, E] -> dense topk_idx [T, K], dst_ranks [T, K],
// slot_in_expert [T, K], and local_counts [E] in one warp-per-token pass.
__global__ void parse_routing_map_kernel(
    const bool* __restrict__ routing_map,
    int32_t* __restrict__ local_counts,
    int32_t* __restrict__ topk_idx,
    int32_t* __restrict__ dst_ranks,
    int32_t* __restrict__ slot_in_expert,
    int T,
    int E,
    int K,
    int E_loc
) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const int global_warp = blockIdx.x * warps_per_block + warp_in_block;
    const int total_warps = gridDim.x * warps_per_block;

    for (int t = global_warp; t < T; t += total_warps) {
        const bool* row = routing_map + (int64_t)t * E;
        int written = 0;
        for (int e0 = 0; e0 < E; e0 += 32) {
            int e = e0 + lane;
            bool active = (e < E) ? row[e] : false;
            unsigned mask = __ballot_sync(0xFFFFFFFFu, active);
            if (active) {
                int pos = written + __popc(mask & ((1u << lane) - 1u));
                if (pos < K) {
                    int64_t out_i = (int64_t)t * K + pos;
                    topk_idx[out_i] = e;
                    dst_ranks[out_i] = e / E_loc;
                    slot_in_expert[out_i] = atomicAdd(&local_counts[e], 1);
                }
            }
            written += __popc(mask);
        }
        for (int k = written + lane; k < K; k += 32) {
            int64_t out_i = (int64_t)t * K + k;
            topk_idx[out_i] = -1;
            dst_ranks[out_i] = -1;
            slot_in_expert[out_i] = -1;
        }
    }
}

__global__ void add_dst_base_kernel(
    const int32_t* __restrict__ topk_idx,
    const int32_t* __restrict__ slot_in_expert,
    const int32_t* __restrict__ dst_base,
    int32_t* __restrict__ dst_rows,
    int N
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        int e = topk_idx[idx];
        dst_rows[idx] = (e >= 0) ? (dst_base[e] + slot_in_expert[idx]) : -1;
    }
}

template <bool HAS_PROBS, bool WRITE_META, bool HAS_SLOTS>
__global__ void fused_dispatch_push_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ probs,
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ dst_ranks,
    const int32_t* __restrict__ dst_rows,
    const uint64_t* __restrict__ peer_x_ptrs,
    const uint64_t* __restrict__ peer_p_ptrs,
    const uint64_t* __restrict__ peer_meta_ptrs,
    const uint64_t* __restrict__ peer_slot_ptrs,
    int T,
    int H,
    int K,
    int rank,
    int max_rows
) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const int global_warp = blockIdx.x * warps_per_block + warp_in_block;
    const int total_warps = gridDim.x * warps_per_block;

    const int H_vec = H >> 3;
    constexpr int UNROLL = 8;

    for (int t = global_warp; t < T; t += total_warps) {
        const uint4* src_row = reinterpret_cast<const uint4*>(x) + (int64_t)t * H_vec;
        if (lane == 0 && (HAS_PROBS || WRITE_META || HAS_SLOTS)) {
            int32_t tok_slot = 0;
            if constexpr (HAS_SLOTS) {
                tok_slot = slot_ids[t];
            }
            for (int k = 0; k < K; ++k) {
                int r = dst_ranks[(int64_t)t * K + k];
                if (r >= 0) {
                    int row = dst_rows[(int64_t)t * K + k];
                    if (row < 0 || row >= max_rows) continue;
                    if constexpr (HAS_PROBS) {
                        reinterpret_cast<float*>(peer_p_ptrs[r])[row] = probs[(int64_t)t * K + k];
                    }
                    if constexpr (WRITE_META) {
                        uint64_t packed = ((uint64_t)(uint32_t)rank << 32) | (uint64_t)(uint32_t)(t * K + k);
                        reinterpret_cast<uint64_t*>(peer_meta_ptrs[r])[row] = packed;
                    }
                    if constexpr (HAS_SLOTS) {
                        reinterpret_cast<int32_t*>(peer_slot_ptrs[r])[row] = tok_slot;
                    }
                }
            }
        }

        for (int c0 = 0; c0 < H_vec; c0 += 32 * UNROLL) {
            uint4 vals[UNROLL];
            #pragma unroll
            for (int u = 0; u < UNROLL; ++u) {
                int idx = c0 + u * 32 + lane;
                if (idx < H_vec) vals[u] = __ldg(src_row + idx);
            }
            for (int k = 0; k < K; ++k) {
                int r = dst_ranks[(int64_t)t * K + k];
                if (r < 0) continue;
                int row = dst_rows[(int64_t)t * K + k];
                if (row < 0 || row >= max_rows) continue;
                uint4* dptr = reinterpret_cast<uint4*>(peer_x_ptrs[r]) + (int64_t)row * H_vec;
                #pragma unroll
                for (int u = 0; u < UNROLL; ++u) {
                    int idx = c0 + u * 32 + lane;
                    if (idx < H_vec) {
                        uint4 v = vals[u];
                        asm volatile(
                            "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                            :: "l"(dptr + idx), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                            : "memory"
                        );
                    }
                }
            }
        }
    }
    __threadfence_system();
}

// Transport per-token int32 slot_ids [T] into peers' expert-major symm_slot buffers using
// the exact (dst_ranks, dst_rows) placement established during fused_dispatch_push_kernel.
__global__ void fused_dispatch_slot_ids_kernel(
    const int32_t* __restrict__ slot_ids,
    const int32_t* __restrict__ dst_ranks,
    const int32_t* __restrict__ dst_rows,
    const uint64_t* __restrict__ peer_slot_ptrs,
    int T,
    int K,
    int max_rows
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * K;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < total; i += stride) {
        int r = dst_ranks[i];
        if (r < 0) continue;
        int row = dst_rows[i];
        if (row < 0 || row >= max_rows) continue;
        int t = i / K;
        reinterpret_cast<int32_t*>(peer_slot_ptrs[r])[row] = slot_ids[t];
    }
    __threadfence_system();
}

template <bool PUSH_DPROBS>
__global__ void fused_combine_push_kernel(
    const __nv_bfloat16* __restrict__ y_local,
    const float* __restrict__ dp_local,
    const uint64_t* __restrict__ meta_local,
    const uint64_t* __restrict__ peer_comb_ptrs,
    const uint64_t* __restrict__ peer_dp_ptrs,
    int M_recv,
    int H
) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const int global_warp = blockIdx.x * warps_per_block + warp_in_block;
    const int total_warps = gridDim.x * warps_per_block;

    const int H_vec = H >> 3;
    constexpr int UNROLL = 8;

    const int rows_per_warp = (M_recv + total_warps - 1) / total_warps;
    const int start_row = global_warp * rows_per_warp;
    const int end_row = min(start_row + rows_per_warp, M_recv);
    if (start_row >= end_row) {
        __threadfence_system();
        return;
    }

    if (H_vec <= 32 * UNROLL) {
        uint64_t cur_packed = __ldg(meta_local + start_row);
        const uint4* cur_src = reinterpret_cast<const uint4*>(y_local) + (int64_t)start_row * H_vec;
        uint4 cur_vals[UNROLL];
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            int idx = u * 32 + lane;
            if (idx < H_vec) cur_vals[u] = __ldg(cur_src + idx);
        }
        float cur_dp = 0.0f;
        if constexpr (PUSH_DPROBS) {
            if (lane == 0) cur_dp = __ldg(dp_local + start_row);
        }

        for (int row = start_row; row < end_row; ++row) {
            uint64_t next_packed = 0;
            uint4 next_vals[UNROLL];
            float next_dp = 0.0f;
            if (row + 1 < end_row) {
                next_packed = __ldg(meta_local + row + 1);
                const uint4* next_src = reinterpret_cast<const uint4*>(y_local) + (int64_t)(row + 1) * H_vec;
                #pragma unroll
                for (int u = 0; u < UNROLL; ++u) {
                    int idx = u * 32 + lane;
                    if (idx < H_vec) next_vals[u] = __ldg(next_src + idx);
                }
                if constexpr (PUSH_DPROBS) {
                    if (lane == 0) next_dp = __ldg(dp_local + row + 1);
                }
            }

            uint32_t orig_rank = (uint32_t)(cur_packed >> 32);
            uint32_t orig_slot = (uint32_t)(cur_packed & 0xFFFFFFFFu);
            if constexpr (PUSH_DPROBS) {
                if (lane == 0) {
                    reinterpret_cast<float*>(peer_dp_ptrs[orig_rank])[orig_slot] = cur_dp;
                }
            }
            uint4* dst_row = reinterpret_cast<uint4*>(peer_comb_ptrs[orig_rank]) + (int64_t)orig_slot * H_vec;
            #pragma unroll
            for (int u = 0; u < UNROLL; ++u) {
                int idx = u * 32 + lane;
                if (idx < H_vec) {
                    uint4 v = cur_vals[u];
                    asm volatile(
                        "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                        :: "l"(dst_row + idx), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                        : "memory"
                    );
                }
            }

            cur_packed = next_packed;
            cur_dp = next_dp;
            #pragma unroll
            for (int u = 0; u < UNROLL; ++u) cur_vals[u] = next_vals[u];
        }
    } else {
        for (int row = start_row; row < end_row; ++row) {
            uint64_t packed = __ldg(meta_local + row);
            uint32_t orig_rank = (uint32_t)(packed >> 32);
            uint32_t orig_slot = (uint32_t)(packed & 0xFFFFFFFFu);
            if constexpr (PUSH_DPROBS) {
                if (lane == 0) {
                    reinterpret_cast<float*>(peer_dp_ptrs[orig_rank])[orig_slot] = __ldg(dp_local + row);
                }
            }
            const uint4* src_row = reinterpret_cast<const uint4*>(y_local) + (int64_t)row * H_vec;
            uint4* dst_row = reinterpret_cast<uint4*>(peer_comb_ptrs[orig_rank]) + (int64_t)orig_slot * H_vec;
            for (int c0 = 0; c0 < H_vec; c0 += 32 * 4) {
                uint4 vals[4];
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    int idx = c0 + u * 32 + lane;
                    if (idx < H_vec) vals[u] = __ldg(src_row + idx);
                }
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    int idx = c0 + u * 32 + lane;
                    if (idx < H_vec) {
                        uint4 v = vals[u];
                        asm volatile(
                            "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                            :: "l"(dst_row + idx), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                            : "memory"
                        );
                    }
                }
            }
        }
    }
    __threadfence_system();
}

template <int K_FIXED>
__global__ void local_reduce_k_fixed_kernel(
    const __nv_bfloat16* __restrict__ comb_buf,
    const int32_t* __restrict__ dst_ranks,
    __nv_bfloat16* __restrict__ out,
    int T,
    int H
) {
    const int H_vec = H >> 3;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    for (int t = blockIdx.x; t < T; t += gridDim.x) {
        const uint4* base = reinterpret_cast<const uint4*>(comb_buf) + (int64_t)t * K_FIXED * H_vec;
        const int32_t* r_row = dst_ranks + (int64_t)t * K_FIXED;
        uint4* out_row = reinterpret_cast<uint4*>(out) + (int64_t)t * H_vec;
        int rk = (lane < K_FIXED) ? __ldg(r_row + lane) : -1;
        unsigned valid_mask = __ballot_sync(0xFFFFFFFFu, rk >= 0);

        for (int idx = tid; idx < H_vec; idx += blockDim.x) {
            uint4 vs[K_FIXED];
            #pragma unroll
            for (int k = 0; k < K_FIXED; ++k) {
                if (valid_mask & (1u << k)) {
                    vs[k] = __ldg(base + (int64_t)k * H_vec + idx);
                }
            }
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int k = 0; k < K_FIXED; ++k) {
                if (valid_mask & (1u << k)) {
                    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&vs[k]);
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        float2 f = __bfloat1622float2(b2[p]);
                        acc[2 * p] += f.x;
                        acc[2 * p + 1] += f.y;
                    }
                }
            }
            uint4 vo;
            __nv_bfloat162* b2o = reinterpret_cast<__nv_bfloat162*>(&vo);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                b2o[p] = __float22bfloat162_rn(make_float2(acc[2 * p], acc[2 * p + 1]));
            }
            out_row[idx] = vo;
        }
    }
}

__global__ void local_reduce_k_kernel(
    const __nv_bfloat16* __restrict__ comb_buf,
    const int32_t* __restrict__ dst_ranks,
    __nv_bfloat16* __restrict__ out,
    int T,
    int K,
    int H
) {
    const int H_vec = H >> 3;
    const int tid = threadIdx.x;
    for (int t = blockIdx.x; t < T; t += gridDim.x) {
        const uint4* base = reinterpret_cast<const uint4*>(comb_buf) + (int64_t)t * K * H_vec;
        const int32_t* r_row = dst_ranks + (int64_t)t * K;
        uint4* out_row = reinterpret_cast<uint4*>(out) + (int64_t)t * H_vec;
        for (int idx = tid; idx < H_vec; idx += blockDim.x) {
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (int k = 0; k < K; ++k) {
                if (r_row[k] < 0) continue;
                uint4 v = __ldg(base + (int64_t)k * H_vec + idx);
                const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 f = __bfloat1622float2(b2[p]);
                    acc[2 * p] += f.x;
                    acc[2 * p + 1] += f.y;
                }
            }
            uint4 vo;
            __nv_bfloat162* b2o = reinterpret_cast<__nv_bfloat162*>(&vo);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                b2o[p] = __float22bfloat162_rn(make_float2(acc[2 * p], acc[2 * p + 1]));
            }
            out_row[idx] = vo;
        }
    }
}

void launch_parse_routing_map(
    torch::Tensor routing_map,
    torch::Tensor local_counts,
    torch::Tensor topk_idx,
    torch::Tensor dst_ranks,
    torch::Tensor slot_in_expert,
    int E_loc
) {
    int T = routing_map.size(0);
    int E = routing_map.size(1);
    int K = topk_idx.size(1);
    auto stream = c10::cuda::getCurrentCUDAStream();
    local_counts.zero_();
    if (T == 0) return;
    int warps_per_block = 8;
    int grid = min((T + warps_per_block - 1) / warps_per_block, 1024);
    parse_routing_map_kernel<<<grid, warps_per_block * 32, 0, stream>>>(
        routing_map.data_ptr<bool>(),
        local_counts.data_ptr<int32_t>(),
        topk_idx.data_ptr<int32_t>(),
        dst_ranks.data_ptr<int32_t>(),
        slot_in_expert.data_ptr<int32_t>(),
        T, E, K, E_loc
    );
}

void launch_exchange_counts(
    torch::Tensor local_counts,
    int local_tk,
    int row_stride,
    torch::Tensor peer_cnt_ptrs,
    int64_t signal_pad_ptrs_dev,
    int barrier_slot,
    int rank,
    int world_size
) {
    int E = local_counts.size(0);
    auto stream = c10::cuda::getCurrentCUDAStream();
    auto* sig = reinterpret_cast<uint64_t*>(signal_pad_ptrs_dev);
    int threads = min(256, max(32, ((E + 32) / 32) * 32));
    symm_exchange_counts_kernel<<<1, threads, 0, stream>>>(
        local_counts.data_ptr<int32_t>(),
        local_tk,
        reinterpret_cast<const uint64_t*>(peer_cnt_ptrs.data_ptr()),
        E, row_stride, rank, world_size
    );
    symm_barrier_kernel<<<1, 32, 0, stream>>>(sig, barrier_slot, rank, world_size, true, true);
}

void launch_add_dst_base(
    torch::Tensor topk_idx,
    torch::Tensor slot_in_expert,
    torch::Tensor dst_base,
    torch::Tensor dst_rows
) {
    int N = topk_idx.numel();
    if (N == 0) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    add_dst_base_kernel<<<(N + 255) / 256, 256, 0, stream>>>(
        topk_idx.data_ptr<int32_t>(),
        slot_in_expert.data_ptr<int32_t>(),
        dst_base.data_ptr<int32_t>(),
        dst_rows.data_ptr<int32_t>(),
        N
    );
}

void launch_dispatch(
    torch::Tensor x,
    torch::Tensor probs,
    torch::Tensor slot_ids,
    torch::Tensor dst_ranks,
    torch::Tensor dst_rows,
    torch::Tensor peer_x_ptrs,
    torch::Tensor peer_p_ptrs,
    torch::Tensor peer_meta_ptrs,
    torch::Tensor peer_slot_ptrs,
    int64_t signal_pad_ptrs_dev,
    int barrier_slot,
    int rank,
    int world_size,
    int num_ctas,
    int num_warps,
    bool has_probs,
    bool write_meta,
    bool has_slots,
    int max_rows
) {
    int T = x.size(0);
    int H = x.size(1);
    int K = dst_ranks.size(1);
    int threads = num_warps * 32;
    auto stream = c10::cuda::getCurrentCUDAStream();
    auto* sig = reinterpret_cast<uint64_t*>(signal_pad_ptrs_dev);
    if (T > 0) {
        if (has_probs && write_meta && has_slots) {
            fused_dispatch_push_kernel<true, true, true><<<num_ctas, threads, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                probs.data_ptr<float>(),
                slot_ids.data_ptr<int32_t>(),
                dst_ranks.data_ptr<int32_t>(),
                dst_rows.data_ptr<int32_t>(),
                reinterpret_cast<const uint64_t*>(peer_x_ptrs.data_ptr()),
                reinterpret_cast<const uint64_t*>(peer_p_ptrs.data_ptr()),
                reinterpret_cast<const uint64_t*>(peer_meta_ptrs.data_ptr()),
                reinterpret_cast<const uint64_t*>(peer_slot_ptrs.data_ptr()),
                T, H, K, rank, max_rows
            );
        } else if (has_probs && write_meta) {
            fused_dispatch_push_kernel<true, true, false><<<num_ctas, threads, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                probs.data_ptr<float>(),
                nullptr,
                dst_ranks.data_ptr<int32_t>(),
                dst_rows.data_ptr<int32_t>(),
                reinterpret_cast<const uint64_t*>(peer_x_ptrs.data_ptr()),
                reinterpret_cast<const uint64_t*>(peer_p_ptrs.data_ptr()),
                reinterpret_cast<const uint64_t*>(peer_meta_ptrs.data_ptr()),
                nullptr,
                T, H, K, rank, max_rows
            );
        } else {
            fused_dispatch_push_kernel<false, false, false><<<num_ctas, threads, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                nullptr,
                nullptr,
                dst_ranks.data_ptr<int32_t>(),
                dst_rows.data_ptr<int32_t>(),
                reinterpret_cast<const uint64_t*>(peer_x_ptrs.data_ptr()),
                nullptr,
                nullptr,
                nullptr,
                T, H, K, rank, max_rows
            );
        }
    }
    symm_barrier_kernel<<<1, 32, 0, stream>>>(sig, barrier_slot, rank, world_size, true, true);
}

void launch_dispatch_slot_ids(
    torch::Tensor slot_ids,
    torch::Tensor dst_ranks,
    torch::Tensor dst_rows,
    torch::Tensor peer_slot_ptrs,
    int64_t signal_pad_ptrs_dev,
    int barrier_slot,
    int rank,
    int world_size,
    int max_rows
) {
    int T = dst_ranks.size(0);
    int K = dst_ranks.size(1);
    auto stream = c10::cuda::getCurrentCUDAStream();
    auto* sig = reinterpret_cast<uint64_t*>(signal_pad_ptrs_dev);
    int total = T * K;
    if (total > 0) {
        int threads = 256;
        int grid = min((total + threads - 1) / threads, 1024);
        fused_dispatch_slot_ids_kernel<<<grid, threads, 0, stream>>>(
            slot_ids.data_ptr<int32_t>(),
            dst_ranks.data_ptr<int32_t>(),
            dst_rows.data_ptr<int32_t>(),
            reinterpret_cast<const uint64_t*>(peer_slot_ptrs.data_ptr()),
            T, K, max_rows
        );
    }
    symm_barrier_kernel<<<1, 32, 0, stream>>>(sig, barrier_slot, rank, world_size, true, true);
}

void launch_combine_push(
    torch::Tensor y_local,
    torch::Tensor dp_local,
    torch::Tensor meta_local,
    torch::Tensor peer_comb_ptrs,
    torch::Tensor peer_dp_ptrs,
    int64_t signal_pad_ptrs_dev,
    int barrier_slot,
    int rank,
    int world_size,
    int num_ctas,
    int num_warps,
    bool push_dprobs
) {
    int M_recv = y_local.size(0);
    int H = y_local.size(1);
    int threads = num_warps * 32;
    auto stream = c10::cuda::getCurrentCUDAStream();
    auto* sig = reinterpret_cast<uint64_t*>(signal_pad_ptrs_dev);
    if (M_recv > 0) {
        if (push_dprobs) {
            fused_combine_push_kernel<true><<<num_ctas, threads, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(y_local.data_ptr()),
                dp_local.data_ptr<float>(),
                reinterpret_cast<const uint64_t*>(meta_local.data_ptr()),
                reinterpret_cast<const uint64_t*>(peer_comb_ptrs.data_ptr()),
                reinterpret_cast<const uint64_t*>(peer_dp_ptrs.data_ptr()),
                M_recv, H
            );
        } else {
            fused_combine_push_kernel<false><<<num_ctas, threads, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(y_local.data_ptr()),
                nullptr,
                reinterpret_cast<const uint64_t*>(meta_local.data_ptr()),
                reinterpret_cast<const uint64_t*>(peer_comb_ptrs.data_ptr()),
                nullptr,
                M_recv, H
            );
        }
    }
    symm_barrier_kernel<<<1, 32, 0, stream>>>(sig, barrier_slot, rank, world_size, true, true);
}

void launch_local_reduce(
    torch::Tensor comb_buf,
    torch::Tensor dst_ranks,
    torch::Tensor out
) {
    int T = out.size(0);
    int H = out.size(1);
    int K = dst_ranks.size(1);
    if (T == 0) return;
    auto stream = c10::cuda::getCurrentCUDAStream();
    int grid = min(T, 65535);
    if (K == 8) {
        int threads = min(128, H >> 3);
        local_reduce_k_fixed_kernel<8><<<grid, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(comb_buf.data_ptr()),
            dst_ranks.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            T, H
        );
    } else if (K == 4) {
        int threads = min(128, H >> 3);
        local_reduce_k_fixed_kernel<4><<<grid, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(comb_buf.data_ptr()),
            dst_ranks.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            T, H
        );
    } else if (K == 6) {
        int threads = min(128, H >> 3);
        local_reduce_k_fixed_kernel<6><<<grid, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(comb_buf.data_ptr()),
            dst_ranks.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            T, H
        );
    } else {
        int threads = min(256, H >> 3);
        local_reduce_k_kernel<<<grid, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(comb_buf.data_ptr()),
            dst_ranks.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            T, K, H
        );
    }
}
"""

_CPP_SRC = """
void launch_parse_routing_map(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int);
void launch_exchange_counts(torch::Tensor, int, int, torch::Tensor, int64_t, int, int, int);
void launch_add_dst_base(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor);
void launch_dispatch(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int, int, int, int, int, bool, bool, bool, int);
void launch_dispatch_slot_ids(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int, int, int, int);
void launch_combine_push(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int, int, int, int, int, bool);
void launch_local_reduce(torch::Tensor, torch::Tensor, torch::Tensor);
"""

_EXT = None


def _unwrap_pg(pg: dist.ProcessGroup) -> dist.ProcessGroup:
    """Unwrap Miles ReloadableProcessGroup (or similar wrapper) to raw C++ ProcessGroup."""
    while hasattr(pg, "group") and pg.group is not None and pg.group is not pg:
        pg = pg.group
    return pg


def _load_so(ext_name: str, so_path: str):
    spec = importlib.util.spec_from_file_location(ext_name, so_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load compiled extension {so_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_ext(ep_group: dist.ProcessGroup):
    global _EXT
    if _EXT is not None:
        return _EXT
    from torch.utils.cpp_extension import load_inline

    src_hash = hashlib.sha256(_CUDA_SRC.encode()).hexdigest()[:10]
    ext_name = f"megatron_symm_nvlink_ep_{src_hash}"
    base_dir = os.environ.get("TORCH_EXTENSIONS_DIR") or "/tmp/torch_extensions"
    build_dir = os.path.join(base_dir, ext_name)
    so_path = os.path.join(build_dir, f"{ext_name}.so")
    os.makedirs(build_dir, exist_ok=True)
    major, minor = torch.cuda.get_device_capability()
    arch_flag = f"-arch=sm_{major}{minor}a" if major >= 9 else f"-arch=sm_{major}{minor}"

    compile_err = None
    if dist.get_rank(ep_group) == 0 and not os.path.exists(so_path):
        try:
            _EXT = load_inline(
                name=ext_name,
                cpp_sources=_CPP_SRC,
                cuda_sources=_CUDA_SRC,
                functions=[
                    "launch_parse_routing_map",
                    "launch_exchange_counts",
                    "launch_add_dst_base",
                    "launch_dispatch",
                    "launch_dispatch_slot_ids",
                    "launch_combine_push",
                    "launch_local_reduce",
                ],
                extra_cuda_cflags=["-O3", "--use_fast_math", arch_flag],
                build_directory=build_dir,
                verbose=False,
            )
        except Exception as exc:
            compile_err = exc
    dist.barrier(group=ep_group)
    if compile_err is not None:
        raise compile_err
    if _EXT is None:
        if not os.path.exists(so_path):
            raise RuntimeError(f"EP rank 0 failed to build {so_path}")
        _EXT = _load_so(ext_name, so_path)
    return _EXT


def _normalize_slot_ids(
    slot_ids: torch.Tensor, expected_num_tokens: int, device: torch.device
) -> torch.Tensor:
    """Validate and normalize per-local-token slot IDs to contiguous CUDA int32 [T]."""
    if not isinstance(slot_ids, torch.Tensor):
        raise TypeError(f"slot_ids must be a torch.Tensor, got {type(slot_ids).__name__}")
    if slot_ids.ndim != 1:
        raise ValueError(
            f"slot_ids must be a 1-D tensor of length {expected_num_tokens}, "
            f"got shape {tuple(slot_ids.shape)}"
        )
    if slot_ids.is_floating_point() or slot_ids.is_complex() or slot_ids.dtype == torch.bool:
        raise ValueError(f"slot_ids must have an integer dtype, got {slot_ids.dtype}")
    if slot_ids.numel() != expected_num_tokens:
        raise ValueError(
            f"slot_ids length ({slot_ids.numel()}) does not match local MoE token count "
            f"({expected_num_tokens})"
        )
    if slot_ids.device != device or slot_ids.dtype != torch.int32 or not slot_ids.is_contiguous():
        slot_ids = slot_ids.to(device=device, dtype=torch.int32).contiguous()
    return slot_ids


def _ep_all_reduce_min(flag: bool, ep_group: dist.ProcessGroup) -> bool:
    """Unanimous EP-wide boolean AND via ReduceOp.MIN (supports NCCL and Gloo)."""
    if dist.get_world_size(ep_group) <= 1:
        return bool(flag)
    backend = dist.get_backend(ep_group)
    device = (
        torch.device("cuda", torch.cuda.current_device())
        if backend == "nccl" and torch.cuda.is_available()
        else torch.device("cpu")
    )
    ok = torch.tensor([1 if flag else 0], dtype=torch.int32, device=device)
    dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=ep_group)
    return bool(ok.item() == 1)


class _SymmNVLinkEPPool:
    """Multi-buffered symmetric pools and high-priority stream for one intra-node EP group."""

    _pools: dict[str, Optional["_SymmNVLinkEPPool"]] = {}

    @classmethod
    def get(
        cls, ep_group: dist.ProcessGroup, num_experts: int, hidden_size: int
    ) -> Optional["_SymmNVLinkEPPool"]:
        raw_group = _unwrap_pg(ep_group)
        key = raw_group.group_name
        if key in cls._pools:
            return cls._pools[key]
        ep_size = dist.get_world_size(ep_group)
        ep_rank = dist.get_rank(ep_group)
        if ep_size <= 1:
            cls._pools[key] = None
            return None
        dev_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        local_eligible = bool(HAVE_SYMM_MEM and ep_size <= dev_count)
        if not _ep_all_reduce_min(local_eligible, ep_group):
            if not local_eligible or ep_rank == 0:
                logger.warning(
                    "[SymmNVLinkEP] disabled on all EP ranks (have_symm_mem=%s, ep_size=%d, "
                    "visible device_count=%d; set RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1 "
                    "for Ray intra-node EP).",
                    HAVE_SYMM_MEM,
                    ep_size,
                    dev_count,
                )
            cls._pools[key] = None
            return None
        pool: Optional[_SymmNVLinkEPPool] = None
        init_exc: Optional[Exception] = None
        try:
            if hasattr(symm_mem, "set_signal_pad_size"):
                symm_mem.set_signal_pad_size(max(symm_mem.get_signal_pad_size(), 64 * ep_size * 4))
            pool = cls(ep_group, raw_group, num_experts, hidden_size)
        except Exception as exc:
            init_exc = exc
            pool = None
        # Unanimous EP-wide agreement: either every EP rank enables Symm EP or all fall back to NCCL together.
        if not _ep_all_reduce_min(pool is not None, ep_group):
            pool = None
            if init_exc is not None:
                logger.warning(
                    "[SymmNVLinkEP] rank %d disabled (unanimous EP fallback to NCCL): %s: %s",
                    ep_rank,
                    type(init_exc).__name__,
                    init_exc,
                )
            elif ep_rank == 0:
                logger.warning(
                    "[SymmNVLinkEP] disabled on all EP ranks because a peer failed initialization "
                    "(unanimous EP fallback to NCCL)."
                )
            cls._pools[key] = None
            return None
        assert pool is not None
        if ep_rank == 0:
            logger.info(
                "[SymmNVLinkEP] enabled on ep_size=%d (dispatch_ctas=%d, combine_ctas=%d, "
                "dispatch_bwd_ctas=%d, warps=%d)",
                ep_size,
                pool.dispatch_ctas,
                pool.combine_ctas,
                pool.dispatch_bwd_ctas,
                pool.num_warps,
            )
        cls._pools[key] = pool
        return pool

    def __init__(
        self,
        ep_group: dist.ProcessGroup,
        raw_group: dist.ProcessGroup,
        num_experts: int,
        hidden_size: int,
    ):
        self.ep_group = ep_group
        self.raw_group = raw_group
        self.ep_rank = dist.get_rank(ep_group)
        self.ep_size = dist.get_world_size(ep_group)
        self.num_experts = num_experts
        self.hidden_size = hidden_size
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.ext = _get_ext(ep_group)
        self.hi_stream = torch.cuda.Stream(device=self.device, priority=-1)
        self.sync_event = torch.cuda.Event()
        self._sync_cpu_buf: Optional[torch.Tensor] = None
        self.dispatch_ctas = int(os.getenv("MEGATRON_SYMM_EP_DISPATCH_CTAS", "48"))
        self.combine_ctas = int(os.getenv("MEGATRON_SYMM_EP_COMBINE_CTAS", "32"))
        self.dispatch_bwd_ctas = int(
            os.getenv("MEGATRON_SYMM_EP_DISPATCH_BWD_CTAS", str(max(self.combine_ctas, 64)))
        )
        self.num_warps = 16

        # Rotating slot indices remove all pre-barriers and consecutive signal-pad CAS contention.
        self._cnt_seq = 0
        self._x_seq = 0
        self._slot_seq = 0
        self._comb_seq = 0
        self._cnt_bar_seq = 0
        self._x_bar_seq = 0
        self._slot_bar_seq = 0
        self._comb_bar_seq = 0

        cnt_shape = (self.ep_size, num_experts + 1)
        self.symm_counts: list[torch.Tensor] = []
        self.hdl_counts = None
        self.peer_cnt_ptrs: list[torch.Tensor] = []
        for i in range(_NUM_CNT_SLOTS):
            buf = symm_mem.empty(cnt_shape, dtype=torch.int32, device=self.device)
            hdl = symm_mem.rendezvous(buf, self.raw_group)
            if i == 0:
                self.hdl_counts = hdl
            self.symm_counts.append(buf)
            self.peer_cnt_ptrs.append(
                torch.tensor(
                    [
                        hdl.get_buffer(r, cnt_shape, torch.int32).data_ptr()
                        for r in range(self.ep_size)
                    ],
                    device=self.device,
                    dtype=torch.uint64,
                )
            )

        self.max_rows = 0
        self.symm_x: list[torch.Tensor] = []
        self.symm_p: list[torch.Tensor] = []
        self.symm_meta: list[torch.Tensor] = []
        self.symm_slot: list[torch.Tensor] = []
        self.symm_comb: list[torch.Tensor] = []
        self.symm_dp: list[torch.Tensor] = []
        self.hdl_x = self.hdl_slot = self.hdl_comb = None
        self._hdls: list[object] = []
        self.peer_x_ptrs: list[torch.Tensor] = []
        self.peer_p_ptrs: list[torch.Tensor] = []
        self.peer_meta_ptrs: list[torch.Tensor] = []
        self.peer_slot_ptrs: list[torch.Tensor] = []
        self.peer_comb_ptrs: list[torch.Tensor] = []
        self.peer_dp_ptrs: list[torch.Tensor] = []
        init_rows = int(os.getenv("MEGATRON_SYMM_EP_INIT_ROWS", "0"))
        if init_rows > 0:
            self.ensure_capacity(init_rows, hidden_size)

    def next_cnt_slot(self) -> tuple[int, int]:
        slot = self._cnt_seq % _NUM_CNT_SLOTS
        bar = self._cnt_bar_seq % _NUM_BARRIER_SLOTS
        self._cnt_seq += 1
        self._cnt_bar_seq += 1
        return slot, bar

    def next_x_slot(self) -> tuple[int, int]:
        slot = self._x_seq % _NUM_X_SLOTS
        bar = self._x_bar_seq % _NUM_BARRIER_SLOTS
        self._x_seq += 1
        self._x_bar_seq += 1
        return slot, bar

    def next_slot_slot(self) -> tuple[int, int]:
        slot = self._slot_seq % _NUM_SLOT_SLOTS
        bar = self._slot_bar_seq % _NUM_BARRIER_SLOTS
        self._slot_seq += 1
        self._slot_bar_seq += 1
        return slot, bar

    def next_comb_slot(self) -> tuple[int, int]:
        slot = self._comb_seq % _NUM_COMB_SLOTS
        bar = self._comb_bar_seq % _NUM_BARRIER_SLOTS
        self._comb_seq += 1
        self._comb_bar_seq += 1
        return slot, bar

    def get_sync_cpu(self, num_local_experts: int) -> torch.Tensor:
        need = num_local_experts + 1
        if self._sync_cpu_buf is None or self._sync_cpu_buf.numel() != need:
            self._sync_cpu_buf = torch.empty((need,), dtype=torch.int64, pin_memory=True)
        return self._sync_cpu_buf

    def ensure_capacity(self, required_rows: int, hidden_size: int) -> None:
        if required_rows <= self.max_rows and hidden_size == self.hidden_size:
            return
        had_existing = self.max_rows > 0
        if had_existing:
            torch.cuda.synchronize()
            dist.barrier(group=self.raw_group)
        cap = max(required_rows, int(self.max_rows * 1.25), 65536)
        cap = ((cap + 65535) // 65536) * 65536
        self.hidden_size = hidden_size
        self.max_rows = cap

        self.symm_x, self.symm_p, self.symm_meta, self.symm_slot = [], [], [], []
        self.symm_comb, self.symm_dp = [], []
        self.peer_x_ptrs, self.peer_p_ptrs, self.peer_meta_ptrs, self.peer_slot_ptrs = (
            [],
            [],
            [],
            [],
        )
        self.peer_comb_ptrs, self.peer_dp_ptrs = [], []
        self.hdl_x = None
        self.hdl_slot = None
        self.hdl_comb = None
        self._hdls = []
        if had_existing:
            torch.cuda.empty_cache()

        for i in range(_NUM_X_SLOTS):
            bx = symm_mem.empty((cap, hidden_size), dtype=torch.bfloat16, device=self.device)
            hx = symm_mem.rendezvous(bx, self.raw_group)
            bp = symm_mem.empty((cap,), dtype=torch.float32, device=self.device)
            hp = symm_mem.rendezvous(bp, self.raw_group)
            bm = symm_mem.empty((cap,), dtype=torch.int64, device=self.device)
            hm = symm_mem.rendezvous(bm, self.raw_group)
            if i == 0:
                self.hdl_x = hx
            self._hdls.extend((hx, hp, hm))
            self.symm_x.append(bx)
            self.symm_p.append(bp)
            self.symm_meta.append(bm)
            self.peer_x_ptrs.append(
                torch.tensor(
                    [
                        hx.get_buffer(r, (cap, hidden_size), torch.bfloat16).data_ptr()
                        for r in range(self.ep_size)
                    ],
                    device=self.device,
                    dtype=torch.uint64,
                )
            )
            self.peer_p_ptrs.append(
                torch.tensor(
                    [
                        hp.get_buffer(r, (cap,), torch.float32).data_ptr()
                        for r in range(self.ep_size)
                    ],
                    device=self.device,
                    dtype=torch.uint64,
                )
            )
            self.peer_meta_ptrs.append(
                torch.tensor(
                    [
                        hm.get_buffer(r, (cap,), torch.int64).data_ptr()
                        for r in range(self.ep_size)
                    ],
                    device=self.device,
                    dtype=torch.uint64,
                )
            )

        for i in range(_NUM_SLOT_SLOTS):
            bs = symm_mem.empty((cap,), dtype=torch.int32, device=self.device)
            hs = symm_mem.rendezvous(bs, self.raw_group)
            if i == 0:
                self.hdl_slot = hs
            self._hdls.append(hs)
            self.symm_slot.append(bs)
            self.peer_slot_ptrs.append(
                torch.tensor(
                    [
                        hs.get_buffer(r, (cap,), torch.int32).data_ptr()
                        for r in range(self.ep_size)
                    ],
                    device=self.device,
                    dtype=torch.uint64,
                )
            )

        for i in range(_NUM_COMB_SLOTS):
            bc = symm_mem.empty((cap, hidden_size), dtype=torch.bfloat16, device=self.device)
            hc = symm_mem.rendezvous(bc, self.raw_group)
            bd = symm_mem.empty((cap,), dtype=torch.float32, device=self.device)
            hd = symm_mem.rendezvous(bd, self.raw_group)
            if i == 0:
                self.hdl_comb = hc
            self._hdls.extend((hc, hd))
            self.symm_comb.append(bc)
            self.symm_dp.append(bd)
            self.peer_comb_ptrs.append(
                torch.tensor(
                    [
                        hc.get_buffer(r, (cap, hidden_size), torch.bfloat16).data_ptr()
                        for r in range(self.ep_size)
                    ],
                    device=self.device,
                    dtype=torch.uint64,
                )
            )
            self.peer_dp_ptrs.append(
                torch.tensor(
                    [
                        hd.get_buffer(r, (cap,), torch.float32).data_ptr()
                        for r in range(self.ep_size)
                    ],
                    device=self.device,
                    dtype=torch.uint64,
                )
            )


@dataclass
class SymmEPState:
    pool: _SymmNVLinkEPPool
    dst_ranks: torch.Tensor
    num_experts: int
    num_local_experts: int
    num_tokens: int
    topk: int
    hidden_size: int
    probs_dtype: torch.dtype
    local_counts: Optional[torch.Tensor] = None
    topk_idx: Optional[torch.Tensor] = None
    slot_in_expert: Optional[torch.Tensor] = None
    dst_rows: Optional[torch.Tensor] = None
    tokens_per_expert_cpu: Optional[torch.Tensor] = None
    m_recv: int = 0
    meta_local: Optional[torch.Tensor] = None
    pending_slot_ids: Optional[torch.Tensor] = None
    dispatched_slot_ids: Optional[torch.Tensor] = None
    has_pre_dispatched_slot_ids: bool = False


def _resolve_symm_state(dispatcher_or_state, *, caller: str) -> SymmEPState:
    if isinstance(dispatcher_or_state, SymmEPState):
        return dispatcher_or_state
    state = getattr(dispatcher_or_state, "_symm_state", None)
    if state is None:
        raise RuntimeError(
            f"{caller} was called while Symmetric NVLink EP is not active on this dispatcher. "
            "Set MEGATRON_USE_SYMM_NVLINK_EP=1 and ensure token_dispatch() ran via Symm NVLink EP, "
            "or check dispatcher.is_symm_nvlink_ep_active before calling."
        )
    return state


def is_symm_nvlink_ep_enabled(
    dispatcher, hidden_states: torch.Tensor, probs: torch.Tensor
) -> bool:
    if os.getenv("MEGATRON_USE_SYMM_NVLINK_EP", "0") != "1":
        return False
    if dispatcher.ep_size <= 1 or dispatcher.tp_size != 1:
        return False
    cfg = dispatcher.config
    if (
        dispatcher.drop_and_pad
        or cfg.moe_router_padding_for_quantization
        or cfg.moe_combine_in_fp32
        or cfg.batch_invariant_mode
        or cfg.moe_ep_invariant_combine
        or not hidden_states.is_cuda
        or hidden_states.dtype != torch.bfloat16
        or hidden_states.shape[-1] % 8 != 0
    ):
        return False
    pool = _SymmNVLinkEPPool.get(
        dispatcher.ep_group, dispatcher.num_experts, hidden_states.shape[-1]
    )
    return pool is not None


def symm_dispatch_preprocess(
    dispatcher,
    hidden_states: torch.Tensor,
    routing_map: torch.Tensor,
    probs: torch.Tensor,
    pending_slot_ids: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, SymmEPState]:
    T, H = hidden_states.shape
    E = dispatcher.num_experts
    E_loc = dispatcher.num_local_experts
    K = dispatcher.config.moe_router_topk
    pool = _SymmNVLinkEPPool.get(dispatcher.ep_group, E, H)
    assert pool is not None

    norm_slot_ids = (
        _normalize_slot_ids(pending_slot_ids, T, pool.device)
        if pending_slot_ids is not None
        else None
    )

    routing_bool = (
        routing_map if routing_map.dtype == torch.bool else routing_map.to(torch.bool)
    ).contiguous()
    local_counts = torch.empty((E,), device=hidden_states.device, dtype=torch.int32)
    topk_idx = torch.empty((T, K), device=hidden_states.device, dtype=torch.int32)
    dst_ranks = torch.empty((T, K), device=hidden_states.device, dtype=torch.int32)
    slot_in_expert = torch.empty((T, K), device=hidden_states.device, dtype=torch.int32)
    pool.ext.launch_parse_routing_map(
        routing_bool, local_counts, topk_idx, dst_ranks, slot_in_expert, E_loc
    )

    valid_mask = topk_idx >= 0
    probs_tk = probs.gather(1, topk_idx.clamp_min(0).long())
    probs_tk = torch.where(valid_mask, probs_tk, probs_tk.new_zeros(()))

    state = SymmEPState(
        pool=pool,
        dst_ranks=dst_ranks,
        num_experts=E,
        num_local_experts=E_loc,
        num_tokens=T,
        topk=K,
        hidden_size=H,
        probs_dtype=probs.dtype,
        local_counts=local_counts,
        topk_idx=topk_idx,
        slot_in_expert=slot_in_expert,
        pending_slot_ids=norm_slot_ids,
        has_pre_dispatched_slot_ids=norm_slot_ids is not None,
    )
    return hidden_states.contiguous(), probs_tk.contiguous(), state


def _run_on_hi_stream(pool: _SymmNVLinkEPPool, fn, *record_tensors: torch.Tensor):
    cur = torch.cuda.current_stream()
    hi = pool.hi_stream
    hi.wait_stream(cur)
    with torch.cuda.stream(hi):
        res = fn()
    for t in record_tensors:
        if t is not None:
            t.record_stream(hi)
    cur.wait_stream(hi)
    return res


class _SymmNVLinkDispatchFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states: torch.Tensor, probs_tk: torch.Tensor, state: SymmEPState):
        pool = state.pool
        E = state.num_experts
        E_loc = state.num_local_experts
        T = state.num_tokens
        K = state.topk
        H = state.hidden_size
        probs_fp32 = (
            probs_tk.float().contiguous()
            if probs_tk.dtype != torch.float32
            else probs_tk.contiguous()
        )
        x_in = hidden_states.contiguous()
        local_counts = state.local_counts
        topk_idx = state.topk_idx
        slot_in_expert = state.slot_in_expert
        assert local_counts is not None and topk_idx is not None and slot_in_expert is not None

        pending_slot_ids = state.pending_slot_ids
        has_slots = pending_slot_ids is not None
        slot_in = (
            pending_slot_ids
            if has_slots
            else torch.empty(0, device=x_in.device, dtype=torch.int32)
        )
        empty_u64 = torch.empty(0, device=x_in.device, dtype=torch.uint64)

        sync_cpu = pool.get_sync_cpu(E_loc)
        dst_rows = torch.empty((T, K), device=x_in.device, dtype=torch.int32)
        can_speculate = pool.max_rows > 0 and H == pool.hidden_size
        cnt_slot, cnt_bar = pool.next_cnt_slot()
        x_slot, x_bar = pool.next_x_slot()
        slot_slot = pool.next_slot_slot()[0] if has_slots else 0

        def _launch_counts_and_maybe_dispatch():
            pool.ext.launch_exchange_counts(
                local_counts,
                T * K,
                pool.symm_counts[cnt_slot].size(1),
                pool.peer_cnt_ptrs[cnt_slot],
                pool.hdl_counts.signal_pad_ptrs_dev,
                cnt_bar,
                pool.ep_rank,
                pool.ep_size,
            )
            all_counts = pool.symm_counts[cnt_slot][:, :E]
            max_tk = pool.symm_counts[cnt_slot][:, -1].max()
            counts_3d = all_counts.view(pool.ep_size, pool.ep_size, E_loc)
            recv_per_rank = counts_3d.sum(dim=(0, 2))
            max_needed = torch.maximum(recv_per_rank.max(), max_tk)
            tpe_gpu = counts_3d[:, pool.ep_rank, :].sum(dim=0, dtype=torch.int64)

            sync_pack = torch.empty((E_loc + 1,), device=x_in.device, dtype=torch.int64)
            sync_pack[:E_loc] = tpe_gpu
            sync_pack[E_loc] = max_needed.to(torch.int64)
            sync_cpu.copy_(sync_pack, non_blocking=True)
            pool.sync_event.record(pool.hi_stream)

            c_des = counts_3d.permute(1, 2, 0).contiguous().view(pool.ep_size, E_loc * pool.ep_size)
            c_des_csum = torch.zeros_like(c_des)
            c_des_csum[:, 1:] = c_des[:, :-1].cumsum(1)
            dst_base = (
                c_des_csum.view(pool.ep_size, E_loc, pool.ep_size)[:, :, pool.ep_rank]
                .reshape(E)
                .contiguous()
            )
            pool.ext.launch_add_dst_base(topk_idx, slot_in_expert, dst_base, dst_rows)

            if can_speculate:
                pool.ext.launch_dispatch(
                    x_in,
                    probs_fp32,
                    slot_in,
                    state.dst_ranks,
                    dst_rows,
                    pool.peer_x_ptrs[x_slot],
                    pool.peer_p_ptrs[x_slot],
                    pool.peer_meta_ptrs[x_slot],
                    pool.peer_slot_ptrs[slot_slot] if has_slots else empty_u64,
                    pool.hdl_x.signal_pad_ptrs_dev,
                    x_bar,
                    pool.ep_rank,
                    pool.ep_size,
                    pool.dispatch_ctas,
                    pool.num_warps,
                    True,
                    True,
                    has_slots,
                    pool.max_rows,
                )

        cur = torch.cuda.current_stream()
        hi = pool.hi_stream
        hi.wait_stream(cur)
        with torch.cuda.stream(hi):
            _launch_counts_and_maybe_dispatch()
        for t in (
            local_counts,
            topk_idx,
            slot_in_expert,
            x_in,
            probs_fp32,
            slot_in,
            state.dst_ranks,
            dst_rows,
        ):
            t.record_stream(hi)

        state.local_counts = None
        state.topk_idx = None
        state.slot_in_expert = None
        state.pending_slot_ids = None
        state.dst_rows = dst_rows

        pool.sync_event.synchronize()
        tpe_cpu = sync_cpu[:E_loc].clone()
        global_max_rows = int(sync_cpu[E_loc].item())
        m = int(tpe_cpu.sum().item())
        state.tokens_per_expert_cpu = tpe_cpu
        state.m_recv = m

        if not can_speculate or global_max_rows > pool.max_rows:
            pool.ensure_capacity(int(global_max_rows * 1.15) + 4096, H)
            x_slot, x_bar = pool.next_x_slot()
            if has_slots:
                slot_slot = pool.next_slot_slot()[0]
            hi.wait_stream(cur)
            with torch.cuda.stream(hi):
                pool.ext.launch_dispatch(
                    x_in,
                    probs_fp32,
                    slot_in,
                    state.dst_ranks,
                    dst_rows,
                    pool.peer_x_ptrs[x_slot],
                    pool.peer_p_ptrs[x_slot],
                    pool.peer_meta_ptrs[x_slot],
                    pool.peer_slot_ptrs[slot_slot] if has_slots else empty_u64,
                    pool.hdl_x.signal_pad_ptrs_dev,
                    x_bar,
                    pool.ep_rank,
                    pool.ep_size,
                    pool.dispatch_ctas,
                    pool.num_warps,
                    True,
                    True,
                    has_slots,
                    pool.max_rows,
                )
            for t in (x_in, probs_fp32, slot_in, state.dst_ranks, dst_rows):
                t.record_stream(hi)

        # Copy dispatched forward activations off the ring buffer directly on hi_stream so
        # the ring slot is immediately free before any subsequent barrier and zero stream-switch lag is paid.
        with torch.cuda.stream(hi):
            out_x = pool.symm_x[x_slot][:m].clone()
            out_p = pool.symm_p[x_slot][:m].to(state.probs_dtype)
            if out_p.data_ptr() == pool.symm_p[x_slot].data_ptr():
                out_p = out_p.clone()
            meta_local = pool.symm_meta[x_slot][:m].clone()
            out_slots = pool.symm_slot[slot_slot][:m].clone() if has_slots else None
        out_x.record_stream(cur)
        out_p.record_stream(cur)
        meta_local.record_stream(cur)
        if out_slots is not None:
            out_slots.record_stream(cur)
        cur.wait_stream(hi)

        state.meta_local = meta_local
        state.dispatched_slot_ids = out_slots
        ctx.state = state
        ctx.save_for_backward(meta_local, state.dst_ranks)
        return out_x, out_p

    @staticmethod
    def backward(ctx, grad_x: torch.Tensor, grad_p: Optional[torch.Tensor]):
        meta_local, dst_ranks = ctx.saved_tensors
        state: SymmEPState = ctx.state
        pool = state.pool
        gx = grad_x.contiguous()
        has_gp = grad_p is not None
        gp_fp32 = (
            (grad_p.float().contiguous() if grad_p.dtype != torch.float32 else grad_p.contiguous())
            if has_gp
            else torch.empty(0, device=gx.device, dtype=torch.float32)
        )
        comb_slot, comb_bar = pool.next_comb_slot()
        dx = torch.empty((state.num_tokens, state.hidden_size), device=gx.device, dtype=gx.dtype)

        def _launch():
            pool.ext.launch_combine_push(
                gx,
                gp_fp32,
                meta_local,
                pool.peer_comb_ptrs[comb_slot],
                pool.peer_dp_ptrs[comb_slot],
                pool.hdl_comb.signal_pad_ptrs_dev,
                comb_bar,
                pool.ep_rank,
                pool.ep_size,
                pool.dispatch_bwd_ctas,
                pool.num_warps,
                has_gp,
            )
            pool.ext.launch_local_reduce(pool.symm_comb[comb_slot], dst_ranks, dx)
            if has_gp:
                dp_raw = pool.symm_dp[comb_slot][: state.num_tokens * state.topk].view(
                    state.num_tokens, state.topk
                )
                return dp_raw.to(state.probs_dtype).masked_fill(dst_ranks < 0, 0)
            return None

        cur = torch.cuda.current_stream()
        dp_tk = _run_on_hi_stream(pool, _launch, gx, gp_fp32, meta_local, dst_ranks, dx)
        dx.record_stream(cur)
        if dp_tk is not None:
            dp_tk.record_stream(cur)
        return dx, dp_tk, None


class _SymmNVLinkCombineFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y_local: torch.Tensor, state: SymmEPState):
        pool = state.pool
        meta_local = state.meta_local
        assert meta_local is not None
        y_in = y_local.contiguous()
        empty_f32 = torch.empty(0, device=y_in.device, dtype=torch.float32)
        comb_slot, comb_bar = pool.next_comb_slot()
        out = torch.empty((state.num_tokens, state.hidden_size), device=y_in.device, dtype=y_in.dtype)

        def _launch():
            pool.ext.launch_combine_push(
                y_in,
                empty_f32,
                meta_local,
                pool.peer_comb_ptrs[comb_slot],
                pool.peer_dp_ptrs[comb_slot],
                pool.hdl_comb.signal_pad_ptrs_dev,
                comb_bar,
                pool.ep_rank,
                pool.ep_size,
                pool.combine_ctas,
                pool.num_warps,
                False,
            )
            pool.ext.launch_local_reduce(pool.symm_comb[comb_slot], state.dst_ranks, out)

        cur = torch.cuda.current_stream()
        _run_on_hi_stream(pool, _launch, y_in, meta_local, state.dst_ranks, out)
        out.record_stream(cur)

        ctx.state = state
        ctx.save_for_backward(state.dst_ranks, state.dst_rows)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        dst_ranks, dst_rows = ctx.saved_tensors
        state: SymmEPState = ctx.state
        pool = state.pool
        go = grad_out.contiguous()
        empty_f32 = torch.empty(0, device=go.device, dtype=torch.float32)
        empty_i32 = torch.empty(0, device=go.device, dtype=torch.int32)
        empty_u64 = torch.empty(0, device=go.device, dtype=torch.uint64)
        x_slot, x_bar = pool.next_x_slot()

        def _launch():
            pool.ext.launch_dispatch(
                go,
                empty_f32,
                empty_i32,
                dst_ranks,
                dst_rows,
                pool.peer_x_ptrs[x_slot],
                pool.peer_p_ptrs[x_slot],
                pool.peer_meta_ptrs[x_slot],
                empty_u64,
                pool.hdl_x.signal_pad_ptrs_dev,
                x_bar,
                pool.ep_rank,
                pool.ep_size,
                pool.dispatch_ctas,
                pool.num_warps,
                False,
                False,
                False,
                pool.max_rows,
            )

        _run_on_hi_stream(pool, _launch, go, dst_ranks, dst_rows)
        # 3-slot symm_x ring keeps dy_local intact across expert mlp.backward + delayed mlp.backward_dw
        # without cloning the ~1 GB dispatched gradient tensor.
        dy_local = pool.symm_x[x_slot][: state.m_recv]
        return dy_local, None


def symm_token_dispatch(hidden_states: torch.Tensor, probs_tk: torch.Tensor, state: SymmEPState):
    return _SymmNVLinkDispatchFn.apply(hidden_states, probs_tk, state)


def symm_dispatch_slot_ids(dispatcher_or_state, slot_ids: torch.Tensor) -> torch.Tensor:
    """Transport per-local-token integer ``slot_ids`` ``[T]`` into expert-major row order ``[M_recv]``.

    Uses the exact ``(dst_ranks, dst_rows)`` placement established by ``symm_token_dispatch``
    for the active forward pass so every received row's slot ID matches ``global_input_tokens``
    row-for-row (including under warp-atomic intra-expert ordering).

    Collective across the EP group: all EP ranks must call this together (including ranks with
    ``T == 0``). Raises ``RuntimeError`` if Symmetric NVLink EP is not active or if
    ``token_dispatch`` has not completed yet.
    """
    state = _resolve_symm_state(dispatcher_or_state, caller="symm_dispatch_slot_ids()")
    if state.dst_rows is None or state.tokens_per_expert_cpu is None:
        raise RuntimeError(
            "symm_dispatch_slot_ids() requires token_dispatch() to have completed first "
            "so destination row indices are populated."
        )
    pool = state.pool
    slot_in = _normalize_slot_ids(slot_ids, state.num_tokens, pool.device)
    slot_slot, slot_bar = pool.next_slot_slot()

    def _launch():
        pool.ext.launch_dispatch_slot_ids(
            slot_in,
            state.dst_ranks,
            state.dst_rows,
            pool.peer_slot_ptrs[slot_slot],
            pool.hdl_slot.signal_pad_ptrs_dev,
            slot_bar,
            pool.ep_rank,
            pool.ep_size,
            pool.max_rows,
        )
        return pool.symm_slot[slot_slot][: state.m_recv].clone()

    cur = torch.cuda.current_stream()
    out_slots = _run_on_hi_stream(pool, _launch, slot_in, state.dst_ranks, state.dst_rows)
    out_slots.record_stream(cur)

    state.dispatched_slot_ids = out_slots
    if not isinstance(dispatcher_or_state, SymmEPState):
        dispatcher_or_state.symm_dispatched_slot_ids = out_slots
    return out_slots


def get_symm_dispatched_slot_ids(
    dispatcher_or_state, *, require: bool = True
) -> Optional[torch.Tensor]:
    """Return the expert-major ``slot_ids`` ``[M_recv]`` transported for the active Symm EP forward.

    When ``require=True`` (the default), raises a clear ``RuntimeError`` if Symmetric NVLink EP
    is inactive or if slot transport was never invoked for this forward pass.
    """
    state = _resolve_symm_state(dispatcher_or_state, caller="get_symm_dispatched_slot_ids()")
    if state.dispatched_slot_ids is None and require:
        raise RuntimeError(
            "Symmetric NVLink EP dispatched tokens without slot-ID transport. "
            "Call dispatcher.set_pending_symm_slot_ids(slot_ids) before dispatch_preprocess() "
            "or dispatcher.symm_dispatch_slot_ids(slot_ids) after token_dispatch()."
        )
    return state.dispatched_slot_ids


def get_symm_token_to_row_metadata(dispatcher_or_state) -> dict:
    """Return the active Symm NVLink EP token-to-row placement metadata after ``token_dispatch()``."""
    state = _resolve_symm_state(dispatcher_or_state, caller="get_symm_token_to_row_metadata()")
    if state.dst_rows is None or state.tokens_per_expert_cpu is None:
        raise RuntimeError(
            "get_symm_token_to_row_metadata() requires token_dispatch() to have completed first."
        )
    return {
        "dst_ranks": state.dst_ranks,
        "dst_rows": state.dst_rows,
        "meta_local": state.meta_local,
        "tokens_per_expert": state.tokens_per_expert_cpu,
        "num_tokens": state.num_tokens,
        "topk": state.topk,
        "m_recv": state.m_recv,
        "dispatched_slot_ids": state.dispatched_slot_ids,
    }


def symm_token_combine(expert_output: torch.Tensor, state: SymmEPState):
    return _SymmNVLinkCombineFn.apply(expert_output, state)


def release_symm_nvlink_ep_pools() -> None:
    _SymmNVLinkEPPool._pools.clear()
