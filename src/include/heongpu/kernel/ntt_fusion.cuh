// Copyright 2026 Alişah Özcan
// Copyright 2026 enCRYPTON-Labs
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#ifndef HEONGPU_NTT_FUSION_H
#define HEONGPU_NTT_FUSION_H

#include "cuda_runtime.h"
#include "gpuntt/ntt_merge/descriptor.cuh"
#include <heongpu/kernel/defines.h>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace heongpu
{
    // Same launch shape and thread entries for a forward stage F and an
    // inverse stage I.
    template <typename F, typename I> constexpr bool same_entries()
    {
        constexpr gpuntt::KernelConfig f = F::config;
        constexpr gpuntt::KernelConfig i = I::config;
        return f.griddim_x == i.griddim_x && f.griddim_y == i.griddim_y &&
               f.blockdim_x == i.blockdim_x && f.blockdim_y == i.blockdim_y &&
               f.shared_memory == i.shared_memory &&
               f.outer_iteration_count == i.outer_iteration_count &&
               f.logm == i.k;
    }

    /**
     * @brief The NTT of ring size 2^LogN modulo X^N + 1 that runs inside
     * HEonGPU's kernels (GPU-NTT device API).
     *
     * For the ring sizes of HEonGPU both directions take two stage kernels.
     * The first forward and the last inverse stage keep the same entries in
     * shared memory, and so do the last forward and the first inverse stage,
     * so one kernel can end a transform and start the next one. A stage
     * kernel transforms polynomial blockIdx.z; the kernel picks its modulus
     * and root table (offset prime << LogN).
     */
    template <int LogN> struct FusedNTT
    {
        using Forward = decltype(gpuntt::Size<(1 << LogN)>() +
                                 gpuntt::Direction<gpuntt::FORWARD>() +
                                 gpuntt::Precision<Data64>() +
                                 gpuntt::ReductionPoly<gpuntt::X_N_plus>() +
                                 gpuntt::Block());
        using Inverse = decltype(gpuntt::Size<(1 << LogN)>() +
                                 gpuntt::Direction<gpuntt::INVERSE>() +
                                 gpuntt::Precision<Data64>() +
                                 gpuntt::ReductionPoly<gpuntt::X_N_plus>() +
                                 gpuntt::Block());

        static_assert(Forward::num_stages == 2 && Inverse::num_stages == 2,
                      "Fused kernels expect two stages per transform");

        using ForwardFirst = typename Forward::template stage<0>;
        using ForwardLast = typename Forward::template stage<1>;
        using InverseFirst = typename Inverse::template stage<0>;
        using InverseLast = typename Inverse::template stage<1>;

        static_assert(same_entries<ForwardFirst, InverseLast>() &&
                          same_entries<ForwardLast, InverseFirst>(),
                      "Stages that are fused need the same entries");

        static constexpr int n = 1 << LogN;

        // Coefficient of entry k in the polynomial of the block.
        __device__ __forceinline__ static int
        coefficient(const gpuntt::ThreadEntries& entries, int k)
        {
            return int(entries.index[k]) & (n - 1);
        }

        // Fills the thread's entries with the coefficients of poly.
        template <typename Stage>
        __device__ __forceinline__ static void load(Data64* shared_memory,
                                                    const Data64* poly)
        {
            const gpuntt::ThreadEntries entries = Stage().entries();
#pragma unroll
            for (int k = 0; k < gpuntt::ThreadEntries::count; k++)
            {
                shared_memory[entries.position[k]] =
                    poly[coefficient(entries, k)];
            }
        }

        // Writes the thread's entries to their coefficients of poly.
        template <typename Stage>
        __device__ __forceinline__ static void
        store(const Data64* shared_memory, Data64* poly)
        {
            const gpuntt::ThreadEntries entries = Stage().entries();
#pragma unroll
            for (int k = 0; k < gpuntt::ThreadEntries::count; k++)
            {
                poly[coefficient(entries, k)] =
                    shared_memory[entries.position[k]];
            }
        }
    };

    // L2 cache size of the current device in bytes.
    inline size_t l2_cache_size()
    {
        int device = 0;
        int bytes = 0;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&bytes, cudaDevAttrL2CacheSize, device);
        return size_t(bytes);
    }

    // Streaming multiprocessors of the current device.
    inline int multiprocessor_count()
    {
        int device = 0;
        int count = 0;
        cudaGetDevice(&device);
        cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, device);
        return count;
    }

    // Calls f(std::integral_constant<int, LogN>()) for ring size 2^n_power.
    template <typename F> void dispatch_ring_size(int n_power, F&& f)
    {
        switch (n_power)
        {
            case 12:
                f(std::integral_constant<int, 12>());
                break;
            case 13:
                f(std::integral_constant<int, 13>());
                break;
            case 14:
                f(std::integral_constant<int, 14>());
                break;
            case 15:
                f(std::integral_constant<int, 15>());
                break;
            case 16:
                f(std::integral_constant<int, 16>());
                break;
            default:
                throw std::invalid_argument(
                    "Fused NTT kernels support ring sizes 2^12 to 2^16");
        }
    }

    // Launches kernel with the launch parameters of Stage for batch
    // polynomials.
    template <typename Stage, typename Kernel, typename... Args>
    void launch_stage(Kernel kernel, int batch, cudaStream_t stream,
                      Args&&... args)
    {
        kernel<<<Stage::grid(batch), Stage::block_dim,
                 Stage::shared_memory_size, stream>>>(
            std::forward<Args>(args)...);
    }

} // namespace heongpu
#endif // HEONGPU_NTT_FUSION_H
