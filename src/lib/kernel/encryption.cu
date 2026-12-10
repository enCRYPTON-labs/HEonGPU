// Copyright 2024-2026 Alişah Özcan
// Copyright 2026 enCRYPTON-Labs
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#include <heongpu/kernel/encryption.cuh>
#include <heongpu/kernel/ntt.cuh>
#include <heongpu/util/util.cuh>
#include <heongpu/kernel/switchkey.cuh>

namespace heongpu
{
    __global__ void encrypt_lwe_kernel(const int32_t* sk,
                                       const int32_t* output_a,
                                       int32_t* output_b, int n, int k)
    {
        extern __shared__ uint32_t sdata[];
        int idx = threadIdx.x;
        int block_x = blockIdx.x;

        int lane = idx & (warpSize - 1);
        int wid = idx >> 5;
        int n_warps = (blockDim.x + warpSize - 1) >> 5;

        for (int seg = block_x; seg < k; seg += gridDim.x)
        {
            int base = seg * n;
            uint32_t local_sum = 0;
            for (int i = idx; i < n; i += blockDim.x)
            {
                uint32_t secret_key = sk[i];
                uint32_t r = output_a[base + i];
                local_sum += (uint32_t) (r * secret_key);
            }

            uint32_t warp_sum = warp_reduce(local_sum);

            if (lane == 0)
                sdata[wid] = warp_sum;
            __syncthreads();

            if (wid == 0)
            {
                uint32_t block_sum = (lane < n_warps ? sdata[lane] : 0);
                block_sum = warp_reduce(block_sum);
                if (lane == 0)
                {
                    output_b[seg] =
                        static_cast<int32_t>(block_sum + output_b[seg]);
                }
            }
            __syncthreads();
        }
    }

    // Last NTT stage of u and its products with both components of the
    // public key (block z = limb r of Q'), for the limbs below count and the
    // P limbs from q_size on.
    template <int LogN>
    __global__ void
    encryption_pk_u_kernel(const Data64* u, const Data64* public_key,
                           Data64* pk_u, const Data64* ntt_table,
                           Modulus64* modulus, int count, int q_size,
                           int extended)
    {
        using NTT = FusedNTT<LogN>;
        using Stage = typename NTT::ForwardLast;
        Data64* shared_memory = Stage::shared_memory();

        const int r = blockIdx.z;
        if (r >= count && r < q_size)
        {
            return;
        }
        const Modulus64 q = modulus[r];
        NTT::template load<Stage>(shared_memory, u + (size_t(r) << LogN));
        Stage().execute(shared_memory, ntt_table + (size_t(r) << LogN), q);

        const gpuntt::ThreadEntries entries = Stage().entries();
#pragma unroll
        for (int e = 0; e < gpuntt::ThreadEntries::count; e++)
        {
            const int j = NTT::coefficient(entries, e);
            const Data64 value = shared_memory[entries.position[e]];
            for (int c = 0; c < 2; c++)
            {
                const size_t poly = (size_t(c) * extended + r) << LogN;
                pk_u[poly + j] =
                    OPERATOR_GPU_64::mult(public_key[poly + j], value, q);
            }
        }
    }

    // Last NTT stage of u, its products with both components of the public
    // key and their first INTT stages (block z = limb r of Q').
    template <int LogN>
    __global__ void encryption_pk_u_inverse_first_kernel(
        const Data64* u, const Data64* public_key, Data64* pk_u,
        const Data64* ntt_table, const Data64* intt_table, Modulus64* modulus,
        int extended)
    {
        using NTT = FusedNTT<LogN>;
        using Stage = typename NTT::ForwardLast;
        using Inverse = typename NTT::InverseFirst;
        Data64* shared_memory = Stage::shared_memory();

        const int r = blockIdx.z;
        const Modulus64 q = modulus[r];
        NTT::template load<Stage>(shared_memory, u + (size_t(r) << LogN));
        Stage().execute(shared_memory, ntt_table + (size_t(r) << LogN), q);

        const gpuntt::ThreadEntries entries = Stage().entries();
        Data64 u_values[gpuntt::ThreadEntries::count];
#pragma unroll
        for (int e = 0; e < gpuntt::ThreadEntries::count; e++)
        {
            u_values[e] = shared_memory[entries.position[e]];
        }

        for (int c = 0; c < 2; c++)
        {
            const size_t poly = (size_t(c) * extended + r) << LogN;
#pragma unroll
            for (int e = 0; e < gpuntt::ThreadEntries::count; e++)
            {
                const int j = NTT::coefficient(entries, e);
                shared_memory[entries.position[e]] =
                    OPERATOR_GPU_64::mult(public_key[poly + j], u_values[e], q);
            }
            __syncthreads();
            Inverse().execute(shared_memory, intt_table + (size_t(r) << LogN),
                              q);
            NTT::template store<Inverse>(shared_memory, pk_u + poly);
            __syncthreads();
        }
    }

    void public_key_encryption_ntt(Data64* u, const Data64* error,
                                   const Data64* public_key,
                                   const Data64* plaintext, Data64* output,
                                   Data64* temp, const Data64* ntt_table,
                                   const Data64* intt_table, Modulus64* modulus,
                                   const Data64* n_inverse, const Data64* half,
                                   const Data64* half_mod,
                                   const Data64* inverse, int count, int q_size,
                                   int p_size, int n_power, cudaStream_t stream)
    {
        const int extended = q_size + p_size;
        Data64* pk_u = temp;
        Data64* mod_down = temp + (size_t(2 * extended) << n_power);
        dispatch_ring_size(n_power,
                           [&](auto log_n)
                           {
                               constexpr int LogN = decltype(log_n)::value;
                               using NTT = FusedNTT<LogN>;
                               launch_stage<typename NTT::ForwardFirst>(
                                   ntt_first_kernel<LogN>, extended, stream, u,
                                   u, ntt_table, modulus);
                               HEONGPU_CUDA_CHECK(cudaGetLastError());

                               launch_stage<typename NTT::ForwardLast>(
                                   encryption_pk_u_kernel<LogN>, extended,
                                   stream, u, public_key, pk_u, ntt_table,
                                   modulus, count, q_size, extended);
                               HEONGPU_CUDA_CHECK(cudaGetLastError());
                           });

        divide_round_lastq_ntt(
            pk_u, error, plaintext, nullptr, output, mod_down, ntt_table,
            intt_table, modulus, n_inverse, half, half_mod, inverse, q_size,
            p_size, extended, count, extended, 1, 0, n_power, stream);
    }

    void public_key_encryption_intt(
        Data64* u, const Data64* error, const Data64* public_key,
        const BFVScaledPlaintext& plain, Data64* output, Data64* temp,
        const Data64* ntt_table, const Data64* intt_table, Modulus64* modulus,
        const Data64* n_inverse, const Data64* half, const Data64* half_mod,
        const Data64* inverse, int q_size, int p_size, int n_power,
        cudaStream_t stream)
    {
        const int extended = q_size + p_size;
        Data64* pk_u = temp;
        Data64* dropped = temp + (size_t(2 * extended) << n_power);
        dispatch_ring_size(n_power,
                           [&](auto log_n)
                           {
                               constexpr int LogN = decltype(log_n)::value;
                               using NTT = FusedNTT<LogN>;
                               launch_stage<typename NTT::ForwardFirst>(
                                   ntt_first_kernel<LogN>, extended, stream, u,
                                   u, ntt_table, modulus);
                               HEONGPU_CUDA_CHECK(cudaGetLastError());

                               launch_stage<typename NTT::ForwardLast>(
                                   encryption_pk_u_inverse_first_kernel<LogN>,
                                   extended, stream, u, public_key, pk_u,
                                   ntt_table, intt_table, modulus, extended);
                               HEONGPU_CUDA_CHECK(cudaGetLastError());
                           });

        divide_round_lastq_intt(pk_u, error, nullptr, output, dropped,
                                intt_table, modulus, n_inverse, half, half_mod,
                                inverse, plain, q_size, p_size, extended,
                                q_size, 2, 0, 0, n_power, stream);
    }

} // namespace heongpu
