// Copyright 2024-2026 Alişah Özcan
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#include <heongpu/kernel/switchkey.cuh>
#include <heongpu/kernel/ntt.cuh>
#include <heongpu/util/devicevector.cuh>
#include <heongpu/util/util.cuh>

namespace heongpu
{

    __global__ void keyswitch_multiply_accumulate_leveled_kernel(
        Data64* input, const Data64* __restrict__ relinkey, Data64* output,
        Modulus64* modulus, int first_rns_mod_count,
        int current_decomp_mod_count, int current_rns_mod_count,
        int iteration_count1, int iteration_count2, int level, int n_power)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x; // Ring Sizes
        int block_y = blockIdx.y; // RNS Modulus Count

        int key_index =
            (block_y < current_decomp_mod_count) ? block_y : (block_y + level);

        int key_offset1 = first_rns_mod_count << n_power;
        int key_offset2 = first_rns_mod_count << (n_power + 1);
        int index = idx + (block_y << n_power);
        int index2 = idx + (key_index << n_power);

        Modulus64 modulus_reg = modulus[key_index];

        Data64 ct_0_sum = 0;
        Data64 ct_1_sum = 0;
#pragma unroll
        for (int i = 0; i < iteration_count1; i++)
        {
            Data64 in_piece1 =
                input[index + (((4 * i) * (current_rns_mod_count)) << n_power)];
            Data64 rk0_1 = __ldg(&relinkey[index2 + (key_offset2 * (4 * i))]);
            Data64 rk1_1 = __ldg(
                &relinkey[index2 + (key_offset2 * (4 * i)) + key_offset1]);

            Data64 in_piece2 =
                input[index +
                      ((((4 * i) + 1) * (current_rns_mod_count)) << n_power)];
            Data64 rk0_2 =
                __ldg(&relinkey[index2 + (key_offset2 * ((4 * i) + 1))]);
            Data64 rk1_2 =
                __ldg(&relinkey[index2 + (key_offset2 * ((4 * i) + 1)) +
                                key_offset1]);

            Data64 in_piece3 =
                input[index +
                      ((((4 * i) + 2) * (current_rns_mod_count)) << n_power)];
            Data64 rk0_3 =
                __ldg(&relinkey[index2 + (key_offset2 * ((4 * i) + 2))]);
            Data64 rk1_3 =
                __ldg(&relinkey[index2 + (key_offset2 * ((4 * i) + 2)) +
                                key_offset1]);

            Data64 in_piece4 =
                input[index +
                      ((((4 * i) + 3) * (current_rns_mod_count)) << n_power)];
            Data64 rk0_4 =
                __ldg(&relinkey[index2 + (key_offset2 * ((4 * i) + 3))]);
            Data64 rk1_4 =
                __ldg(&relinkey[index2 + (key_offset2 * ((4 * i) + 3)) +
                                key_offset1]);

            Data64 mult0_1 =
                OPERATOR_GPU_64::mult(in_piece1, rk0_1, modulus_reg);
            Data64 mult1_1 =
                OPERATOR_GPU_64::mult(in_piece1, rk1_1, modulus_reg);

            Data64 mult0_2 =
                OPERATOR_GPU_64::mult(in_piece2, rk0_2, modulus_reg);
            Data64 mult1_2 =
                OPERATOR_GPU_64::mult(in_piece2, rk1_2, modulus_reg);

            Data64 mult0_3 =
                OPERATOR_GPU_64::mult(in_piece3, rk0_3, modulus_reg);
            Data64 mult1_3 =
                OPERATOR_GPU_64::mult(in_piece3, rk1_3, modulus_reg);

            Data64 mult0_4 =
                OPERATOR_GPU_64::mult(in_piece4, rk0_4, modulus_reg);
            Data64 mult1_4 =
                OPERATOR_GPU_64::mult(in_piece4, rk1_4, modulus_reg);

            ct_0_sum = OPERATOR_GPU_64::add(ct_0_sum, mult0_1, modulus_reg);
            ct_1_sum = OPERATOR_GPU_64::add(ct_1_sum, mult1_1, modulus_reg);

            ct_0_sum = OPERATOR_GPU_64::add(ct_0_sum, mult0_2, modulus_reg);
            ct_1_sum = OPERATOR_GPU_64::add(ct_1_sum, mult1_2, modulus_reg);

            ct_0_sum = OPERATOR_GPU_64::add(ct_0_sum, mult0_3, modulus_reg);
            ct_1_sum = OPERATOR_GPU_64::add(ct_1_sum, mult1_3, modulus_reg);

            ct_0_sum = OPERATOR_GPU_64::add(ct_0_sum, mult0_4, modulus_reg);
            ct_1_sum = OPERATOR_GPU_64::add(ct_1_sum, mult1_4, modulus_reg);
        }

        int loop_offset = iteration_count1 * 4;
#pragma unroll
        for (int i = loop_offset; i < loop_offset + iteration_count2; i++)
        {
            Data64 in_piece1 =
                input[index + ((i * (current_rns_mod_count)) << n_power)];
            Data64 rk0_1 = __ldg(&relinkey[index2 + (key_offset2 * i)]);
            Data64 rk1_1 =
                __ldg(&relinkey[index2 + (key_offset2 * i) + key_offset1]);

            Data64 mult0_1 =
                OPERATOR_GPU_64::mult(in_piece1, rk0_1, modulus_reg);
            Data64 mult1_1 =
                OPERATOR_GPU_64::mult(in_piece1, rk1_1, modulus_reg);

            ct_0_sum = OPERATOR_GPU_64::add(ct_0_sum, mult0_1, modulus_reg);
            ct_1_sum = OPERATOR_GPU_64::add(ct_1_sum, mult1_1, modulus_reg);
        }

        output[index] = ct_0_sum;
        output[index + (current_rns_mod_count << n_power)] = ct_1_sum;
    }

    __global__ void global_memory_replace_kernel(Data64* input, Data64* output,
                                                 int n_power)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x; // Ring Sizes
        int block_y = blockIdx.y; // Decomposition Modulus Count (Q_size)
        int block_z = blockIdx.z; // Cipher Size (2)

        int location =
            idx + (block_y << n_power) + ((gridDim.y << n_power) * block_z);

        Data64 in_reg = input[location];

        output[location] = in_reg;
    }

    __global__ void
    global_memory_replace_offset_kernel(Data64* input, Data64* output,
                                        int current_decomposition_count,
                                        int n_power)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x; // Ring Sizes
        int block_y = blockIdx.y; // Decomposition Modulus Count (Q_size)
        int block_z = blockIdx.z; // Cipher Size (2)

        int location_in = idx + (block_y << n_power) +
                          ((current_decomposition_count << n_power) * block_z);
        int location_out =
            idx + (block_y << n_power) + ((gridDim.y << n_power) * block_z);

        Data64 in_reg = input[location_in];

        output[location_out] = in_reg;
    }

    __global__ void negacyclic_shift_poly_coeffmod_kernel(Data64* cipher_in,
                                                          Data64* cipher_out,
                                                          Modulus64* modulus,
                                                          int shift,
                                                          int n_power)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x; // Ring Sizes
        int block_y = blockIdx.y; // Decomposition Modulus Count
        int block_z = blockIdx.z; // Cipher Size (2)

        int coeff_count_minus_one = (1 << n_power) - 1;

        int index_raw = idx + shift;
        int index = index_raw & coeff_count_minus_one;
        Data64 result_value = cipher_in[idx + (block_y << n_power) +
                                        ((gridDim.y << n_power) * block_z)];

        if ((index_raw >> n_power) & 1)
        {
            result_value = (modulus[block_y].value - result_value);
        }

        cipher_out[index + (block_y << n_power) +
                   ((gridDim.y << n_power) * block_z)] = result_value;
    }

    // Modulus index of limb r of the extended basis Q_l * P at level depth.
    __device__ __forceinline__ int extended_prime(int r, int count, int depth)
    {
        return (r < count) ? r : (r + depth);
    }

    // The values that the base conversion of digit j (block y) shares
    // between its output limbs: the partial products [c_i * Mi_inv_i]_{q_i}
    // of its limbs (count limbs of partials) and the rounded overflow
    // estimate (digit_count limbs of overflow).
    __global__ void
    decompose_partials_kernel(const Data64* c1, Data64* partials,
                              Data64* overflow, Modulus64* modulus,
                              const Data64* Mi_inv, const int* I_j_,
                              const int* I_location_, int n_power)
    {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int digit = blockIdx.y;
        const int I_j = I_j_[digit];
        const int I_location = I_location_[digit];

        float r = 0;
        for (int i = 0; i < I_j; i++)
        {
            const size_t location = (size_t(I_location + i) << n_power) + idx;
            const Data64 partial = OPERATOR_GPU_64::mult(
                c1[location], Mi_inv[I_location + i], modulus[I_location + i]);
            partials[location] = partial;
            const float div = static_cast<float>(partial);
            const float mod = static_cast<float>(modulus[I_location + i].value);
            r += (div / mod);
        }
        r = round(r);
        overflow[(size_t(digit) << n_power) + idx] = static_cast<Data64>(r);
    }

    // Most primes of a digit whose partial products decompose_ntt_first_kernel
    // keeps in registers; further ones are read again for each limb.
    constexpr int kMaxCachedDigitPrimes = 8;

    // ModUp of c1 (coefficient form, count limbs) to the extended basis and
    // the first NTT stage of each digit limb. OnePrime: every digit is one
    // prime, lifted to its centered representative (block z = j * extended
    // + r for limb r of digit j). Otherwise c1 holds the partial products
    // and overflow the estimates of decompose_partials_kernel, limb r is
    // sum_i partial_i * matrix_ri - overflow * prod_r with products by the
    // Shoup constants of matrix and prod, and block z handles limbs
    // g * group to g * group + group - 1 of digit j (z = j * groups + g) with
    // the first Cached partial products of each coefficient read once.
    template <int LogN, bool OnePrime, int Cached>
    __global__ void __launch_bounds__(256, OnePrime ? 1 : (Cached <= 5 ? 5 : 4))
        decompose_ntt_first_kernel(const Data64* c1, const Data64* overflow,
                                   Data64* digits, const Data64* ntt_table,
                                   Modulus64* modulus,
                                   const Data64* base_change_matrix,
                                   const Data64* matrix_shoup,
                                   const Data64* prod, const Data64* prod_shoup,
                                   const int* I_j_, const int* I_location_,
                                   int count, int extended, int depth,
                                   int group)
    {
        using NTT = FusedNTT<LogN>;
        using Stage = typename NTT::ForwardFirst;
        constexpr int entry_count = gpuntt::ThreadEntries::count;
        Data64* shared_memory = Stage::shared_memory();
        const gpuntt::ThreadEntries entries = Stage().entries();

        if constexpr (OnePrime)
        {
            const int digit = blockIdx.z / extended;
            const int prime =
                extended_prime(blockIdx.z % extended, count, depth);
            const Modulus64 q = modulus[prime];
#pragma unroll
            for (int e = 0; e < entry_count; e++)
            {
                const int j = NTT::coefficient(entries, e);
                const Data64 value = c1[(size_t(digit) << LogN) + j];
                const Data64 p = modulus[digit].value;
                // The centered representative is value - p when
                // value > p / 2; its residues are those of -(p - value).
                const bool negative = value > (p >> 1);
                const Data64 magnitude = negative ? (p - value) : value;
                Data64 result = OPERATOR_GPU_64::reduce_forced(magnitude, q);
                if (negative && result != 0)
                {
                    result = q.value - result;
                }
                shared_memory[entries.position[e]] = result;
            }
            Stage().execute(shared_memory, ntt_table + (size_t(prime) << LogN),
                            q);
            Stage().store(shared_memory, digits);
        }
        else
        {
            const int groups = (extended + group - 1) / group;
            const int digit = blockIdx.z / groups;
            const int first = (blockIdx.z % groups) * group;
            const int last = min(first + group, extended);
            const int I_j = I_j_[digit];
            const int I_location = I_location_[digit];

            // The partial products and the overflow estimate of the digit at
            // the thread's coefficients.
            Data64 partials[entry_count][Cached];
            Data64 overflows[entry_count];
#pragma unroll
            for (int e = 0; e < entry_count; e++)
            {
                const int j = NTT::coefficient(entries, e);
#pragma unroll
                for (int i = 0; i < Cached; i++)
                {
                    if (i < I_j)
                    {
                        partials[e][i] =
                            c1[(size_t(I_location + i) << LogN) + j];
                    }
                }
                overflows[e] = overflow[(size_t(digit) << LogN) + j];
            }

            for (int r = first; r < last; r++)
            {
                const int prime = extended_prime(r, count, depth);
                const Modulus64 q = modulus[prime];
                const int row = (r * I_j) + (I_location * extended);
                const int column = r + (digit * extended);
#pragma unroll
                for (int e = 0; e < entry_count; e++)
                {
                    Data64 sum = 0;
#pragma unroll
                    for (int i = 0; i < Cached; i++)
                    {
                        if (i < I_j)
                        {
                            sum = OPERATOR_GPU_64::add(
                                sum,
                                shoup_mult(partials[e][i],
                                           base_change_matrix[row + i],
                                           matrix_shoup[row + i], q.value),
                                q);
                        }
                    }
                    for (int i = Cached; i < I_j; i++)
                    {
                        const int j = NTT::coefficient(entries, e);
                        sum = OPERATOR_GPU_64::add(
                            sum,
                            shoup_mult(c1[(size_t(I_location + i) << LogN) + j],
                                       base_change_matrix[row + i],
                                       matrix_shoup[row + i], q.value),
                            q);
                    }
                    const Data64 r_mul =
                        shoup_mult(overflows[e], prod[column],
                                   prod_shoup[column], q.value);
                    shared_memory[entries.position[e]] =
                        OPERATOR_GPU_64::sub(sum, r_mul, q);
                }

                Stage().execute(shared_memory,
                                ntt_table + (size_t(prime) << LogN), q);
                NTT::template store<Stage>(
                    shared_memory,
                    digits + ((size_t(digit) * extended + r) << LogN));
                __syncthreads();
            }
        }
    }

    // Last NTT stage of the digit limbs (block z = j * extended + r).
    template <int LogN>
    __global__ void decompose_ntt_last_kernel(Data64* digits,
                                              const Data64* ntt_table,
                                              Modulus64* modulus, int count,
                                              int extended, int depth)
    {
        using NTT = FusedNTT<LogN>;
        using Stage = typename NTT::ForwardLast;
        Data64* shared_memory = Stage::shared_memory();

        const int prime = extended_prime(blockIdx.z % extended, count, depth);
        const Modulus64 q = modulus[prime];
        Stage().load(shared_memory, digits, q);
        Stage().execute(shared_memory, ntt_table + (size_t(prime) << LogN), q);
        Stage().store(shared_memory, digits);
    }

    // Slot of coefficient j of an NTT-domain polynomial after the automorphism
    // whose inverse is galois_elt_inverse: slot j holds the evaluation at the
    // root of exponent 2 * bitrev(j) + 1, which moves to the slot of exponent
    // galois_elt_inverse times it.
    __device__ __forceinline__ int
    automorphism_destination(int j, int galois_elt_inverse, int log_n)
    {
        const int shift = 32 - log_n;
        const int exponent = 2 * int(__brev(j) >> shift) + 1;
        const int moved =
            int((static_cast<long long>(galois_elt_inverse) * exponent) %
                (2 << log_n));
        return int(__brev((moved - 1) >> 1) >> shift);
    }

    // sum_k baby[indices[k]] * plaintexts[k] for coefficient j of limb r of
    // both components (NTT domain, extended limbs).
    __device__ __forceinline__ void
    bsgs_inner_product(const BSGSInnerProduct& inner, int r, int j,
                       int extended, int log_n, Modulus64 q, Data64& sum0,
                       Data64& sum1)
    {
        sum0 = 0;
        sum1 = 0;
        for (int k = 0; k < inner.count; k++)
        {
            const Data64* ct =
                inner.baby +
                ((size_t(inner.indices[k]) * 2 * extended + r) << log_n) + j;
            const Data64 pt =
                inner.plaintexts[((size_t(k) * extended + r) << log_n) + j];
            sum0 = OPERATOR_GPU_64::add(sum0,
                                        OPERATOR_GPU_64::mult(ct[0], pt, q), q);
            sum1 = OPERATOR_GPU_64::add(
                sum1,
                OPERATOR_GPU_64::mult(ct[size_t(extended) << log_n], pt, q), q);
        }
    }

    // Last NTT stage of the digits and their products with the key, summed
    // over the digits: limb r of component c of output is
    // sum_j NTT(digit_j)_r * key[j][c][r] (block z = r). With DigitsComplete
    // the digits are already in the NTT domain; with InverseFirst the sums
    // leave after the first INTT stage. With Rotate the sums, plus addend in
    // component 0, are permuted by the automorphism whose inverse is
    // galois_elt_inverse and added to output (a giant step of BSGS).
    template <int LogN, bool DigitsComplete, bool InverseFirst, bool Rotate>
    __global__ void keyswitch_multiply_accumulate_ntt_kernel(
        const Data64* digits, const Data64* __restrict__ key, Data64* output,
        const Data64* ntt_table, const Data64* intt_table, Modulus64* modulus,
        int count, int extended, int depth, int digit_count, int key_extended,
        const Data64* addend, int galois_elt_inverse)
    {
        using NTT = FusedNTT<LogN>;
        using Stage = typename NTT::ForwardLast;
        Data64* shared_memory = Stage::shared_memory();

        const int r = blockIdx.z;
        const int prime = extended_prime(r, count, depth);
        const Modulus64 q = modulus[prime];
        const Data64* roots = ntt_table + (size_t(prime) << LogN);
        const size_t key_component = size_t(key_extended) << LogN;
        const Data64* key_limb = key + (size_t(prime) << LogN);

        const gpuntt::ThreadEntries entries = Stage().entries();
        int index[gpuntt::ThreadEntries::count];
        Data64 sum0[gpuntt::ThreadEntries::count] = {};
        Data64 sum1[gpuntt::ThreadEntries::count] = {};
#pragma unroll
        for (int e = 0; e < gpuntt::ThreadEntries::count; e++)
        {
            index[e] = NTT::coefficient(entries, e);
        }

        for (int digit = 0; digit < digit_count; digit++)
        {
            const Data64* digit_poly =
                digits + ((size_t(digit) * extended + r) << LogN);
            if constexpr (!DigitsComplete)
            {
                NTT::template load<Stage>(shared_memory, digit_poly);
                Stage().execute(shared_memory, roots, q);
            }
            const Data64* key0 = key_limb + 2 * key_component * digit;
            const Data64* key1 = key0 + key_component;
#pragma unroll
            for (int e = 0; e < gpuntt::ThreadEntries::count; e++)
            {
                const Data64 value = DigitsComplete
                                         ? digit_poly[index[e]]
                                         : shared_memory[entries.position[e]];
                sum0[e] = OPERATOR_GPU_64::add(
                    sum0[e],
                    OPERATOR_GPU_64::mult(value, __ldg(key0 + index[e]), q), q);
                sum1[e] = OPERATOR_GPU_64::add(
                    sum1[e],
                    OPERATOR_GPU_64::mult(value, __ldg(key1 + index[e]), q), q);
            }
        }

        Data64* out0 = output + (size_t(r) << LogN);
        Data64* out1 = output + ((size_t(extended) + r) << LogN);
        if constexpr (InverseFirst)
        {
            using Inverse = typename NTT::InverseFirst;
            const Data64* inverse_roots = intt_table + (size_t(prime) << LogN);
#pragma unroll
            for (int e = 0; e < gpuntt::ThreadEntries::count; e++)
            {
                shared_memory[entries.position[e]] = sum0[e];
            }
            __syncthreads();
            Inverse().execute(shared_memory, inverse_roots, q);
            NTT::template store<Inverse>(shared_memory, out0);
#pragma unroll
            for (int e = 0; e < gpuntt::ThreadEntries::count; e++)
            {
                shared_memory[entries.position[e]] = sum1[e];
            }
            __syncthreads();
            Inverse().execute(shared_memory, inverse_roots, q);
            NTT::template store<Inverse>(shared_memory, out1);
        }
        else if constexpr (Rotate)
        {
#pragma unroll
            for (int e = 0; e < gpuntt::ThreadEntries::count; e++)
            {
                const int j = index[e];
                const int destination =
                    automorphism_destination(j, galois_elt_inverse, LogN);
                const Data64 value0 = OPERATOR_GPU_64::add(
                    sum0[e], addend[(size_t(r) << LogN) + j], q);
                out0[destination] =
                    OPERATOR_GPU_64::add(out0[destination], value0, q);
                out1[destination] =
                    OPERATOR_GPU_64::add(out1[destination], sum1[e], q);
            }
        }
        else
        {
#pragma unroll
            for (int e = 0; e < gpuntt::ThreadEntries::count; e++)
            {
                out0[index[e]] = sum0[e];
                out1[index[e]] = sum1[e];
            }
        }
    }

    // Baby steps of BSGS (one thread per coefficient, block y = limb r of
    // the extended basis): for each step b, the products of the digits (NTT
    // domain) with keys[b] summed over the digits, plus P * c0 in component
    // 0, permuted by the automorphism of galois_elt_inverse[b]; a step
    // without key gets (P * c0, P * c1). c holds the two components of the
    // ciphertext (count limbs, NTT domain); P is 0 modulo the P primes.
    __global__ void bsgs_baby_step_kernel(
        const Data64* digits, const Data64* c, const Data64* P_mod_q,
        BSGSBabySteps steps, Modulus64* modulus, int count, int extended,
        int depth, int digit_count, int key_extended, int n_power)
    {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int r = blockIdx.y;
        const int prime = extended_prime(r, count, depth);
        const Modulus64 q = modulus[prime];

        Data64 pc0 = 0;
        Data64 pc1 = 0;
        if (r < count)
        {
            pc0 = OPERATOR_GPU_64::mult(c[(size_t(r) << n_power) + idx],
                                        P_mod_q[r], q);
            pc1 = OPERATOR_GPU_64::mult(c[(size_t(count + r) << n_power) + idx],
                                        P_mod_q[r], q);
        }

        Data64 sum0[kMaxBabySteps] = {};
        Data64 sum1[kMaxBabySteps] = {};
        const size_t key_component = size_t(key_extended) << n_power;
        for (int digit = 0; digit < digit_count; digit++)
        {
            const Data64 value =
                digits[((size_t(digit) * extended + r) << n_power) + idx];
            const size_t key_offset =
                2 * key_component * digit + (size_t(prime) << n_power) + idx;
#pragma unroll
            for (int b = 0; b < kMaxBabySteps; b++)
            {
                if (b < steps.count && steps.keys[b])
                {
                    const Data64* key = steps.keys[b] + key_offset;
                    sum0[b] = OPERATOR_GPU_64::add(
                        sum0[b], OPERATOR_GPU_64::mult(value, __ldg(key), q),
                        q);
                    sum1[b] = OPERATOR_GPU_64::add(
                        sum1[b],
                        OPERATOR_GPU_64::mult(value, __ldg(key + key_component),
                                              q),
                        q);
                }
            }
        }

#pragma unroll
        for (int b = 0; b < kMaxBabySteps; b++)
        {
            if (b < steps.count)
            {
                Data64* out0 = steps.outputs[b] + (size_t(r) << n_power);
                Data64* out1 =
                    steps.outputs[b] + (size_t(extended + r) << n_power);
                if (steps.keys[b])
                {
                    const int destination = automorphism_destination(
                        idx, steps.galois_elt_inverse[b], n_power);
                    out0[destination] = OPERATOR_GPU_64::add(sum0[b], pc0, q);
                    out1[destination] = sum1[b];
                }
                else
                {
                    out0[idx] = pc0;
                    out1[idx] = pc1;
                }
            }
        }
    }

    // Inner products of BSGS for both components (one thread per
    // coefficient, block y = limb), stored to output or added to it.
    __global__ void bsgs_inner_product_kernel(BSGSInnerProduct inner,
                                              Data64* output,
                                              Modulus64* modulus, int count,
                                              int extended, int depth,
                                              bool accumulate, int n_power)
    {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int r = blockIdx.y;
        const Modulus64 q = modulus[extended_prime(r, count, depth)];
        Data64 sum[2];
        bsgs_inner_product(inner, r, idx, extended, n_power, q, sum[0], sum[1]);
#pragma unroll
        for (int c = 0; c < 2; c++)
        {
            Data64& out = output[((size_t(c) * extended + r) << n_power) + idx];
            out = accumulate ? OPERATOR_GPU_64::add(out, sum[c], q) : sum[c];
        }
    }

    // Inner products of BSGS (block z = limb r of the extended basis):
    // component 0 to u0, component 1 to u1 after the first INTT stage.
    template <int LogN>
    __global__ void
    bsgs_inner_product_intt_kernel(BSGSInnerProduct inner, Data64* u0,
                                   Data64* u1, const Data64* intt_table,
                                   Modulus64* modulus, int count, int extended,
                                   int depth)
    {
        using NTT = FusedNTT<LogN>;
        using Stage = typename NTT::InverseFirst;
        Data64* shared_memory = Stage::shared_memory();

        const int r = blockIdx.z;
        const int prime = extended_prime(r, count, depth);
        const Modulus64 q = modulus[prime];
        const gpuntt::ThreadEntries entries = Stage().entries();
#pragma unroll
        for (int e = 0; e < gpuntt::ThreadEntries::count; e++)
        {
            const int j = NTT::coefficient(entries, e);
            Data64 sum0;
            Data64 sum1;
            bsgs_inner_product(inner, r, j, extended, LogN, q, sum0, sum1);
            u0[(size_t(r) << LogN) + j] = sum0;
            shared_memory[entries.position[e]] = sum1;
        }
        Stage().execute(shared_memory, intt_table + (size_t(prime) << LogN), q);
        NTT::template store<Stage>(shared_memory, u1 + (size_t(r) << LogN));
    }

    // Most primes that ModDown drops at once.
    constexpr int kMaxDroppedPrimes = 15;

    // First INTT stage of the dropped limbs (block z = c * dropped_count +
    // k for limb stride - dropped_count + k of component c).
    template <int LogN>
    __global__ void divide_round_lastq_ntt_inverse_first_kernel(
        const Data64* input, Data64* output, const Data64* intt_table,
        Modulus64* modulus, int dropped_first, int dropped_count, int stride)
    {
        using NTT = FusedNTT<LogN>;
        using Stage = typename NTT::InverseFirst;
        Data64* shared_memory = Stage::shared_memory();

        const int component = blockIdx.z / dropped_count;
        const int k = blockIdx.z % dropped_count;
        const int prime = dropped_first + k;
        const Data64* poly =
            input +
            ((size_t(component) * stride + stride - dropped_count + k) << LogN);
        NTT::template load<Stage>(shared_memory, poly);
        Stage().execute(shared_memory, intt_table + (size_t(prime) << LogN),
                        modulus[prime]);
        Stage().store(shared_memory, output);
    }

    // Last INTT stage of the dropped limbs, plus the dropped limbs of error
    // (coefficient form, layout of the input) if given. With one dropped
    // prime the limb is stored rounded, [x + half]_p.
    template <int LogN>
    __global__ void divide_round_lastq_ntt_inverse_last_kernel(
        Data64* dropped, const Data64* error, const Data64* intt_table,
        Modulus64* modulus, const Data64* n_inverse, const Data64* half,
        int dropped_first, int dropped_count, int stride)
    {
        using NTT = FusedNTT<LogN>;
        using Stage = typename NTT::InverseLast;
        Data64* shared_memory = Stage::shared_memory();

        const int component = blockIdx.z / dropped_count;
        const int k = blockIdx.z % dropped_count;
        const int prime = dropped_first + k;
        const Modulus64 p = modulus[prime];
        Stage().load(shared_memory, dropped, p);
        Stage().execute(shared_memory, intt_table + (size_t(prime) << LogN), p);

        const Data64 p_n_inverse = n_inverse[prime];
        const Data64* error_poly =
            error
                ? error +
                      ((size_t(component) * stride + stride - dropped_count + k)
                       << LogN)
                : nullptr;
        Data64* poly = dropped + (size_t(blockIdx.z) << LogN);
        const gpuntt::ThreadEntries entries = Stage().entries();
#pragma unroll
        for (int e = 0; e < gpuntt::ThreadEntries::count; e++)
        {
            const int j = NTT::coefficient(entries, e);
            Data64 x = OPERATOR_GPU_64::mult(shared_memory[entries.position[e]],
                                             p_n_inverse, p);
            if (error_poly)
            {
                x = OPERATOR_GPU_64::add(x, error_poly[j], p);
            }
            if (dropped_count == 1)
            {
                x = OPERATOR_GPU_64::add(x, half[0], p);
            }
            poly[j] = x;
        }
    }

    // The rounded values of the steps of ModDown for several dropped primes,
    // which depend only on the dropped limbs: step s drops the prime
    // p = dropped_first + dropped_count - 1 - s, rounding its limb y to
    // [y + half_s]_p and dividing the lower limbs x by p as
    // (x - ([y + half_s]_q - half_mod)) * inverse. Limb k of component c of
    // dropped is replaced by the rounded value of step dropped_count - 1 - k
    // (one thread per coefficient and component).
    __global__ void divide_round_lastq_ntt_round_kernel(
        Data64* dropped, Modulus64* modulus, const Data64* half,
        const Data64* half_mod, const Data64* inverse, int dropped_first,
        int dropped_count, int location_step, int n_power)
    {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        Data64* polys =
            dropped + ((size_t(blockIdx.y) * dropped_count) << n_power);

        Data64 last[kMaxDroppedPrimes];
        for (int k = 0; k < dropped_count; k++)
        {
            last[k] = polys[(size_t(k) << n_power) + idx];
        }

        int location = 0;
        for (int step = 0; step < dropped_count; step++)
        {
            const int top = dropped_count - 1 - step;
            const Data64 rounded = OPERATOR_GPU_64::add(
                last[top], half[step], modulus[dropped_first + top]);
            for (int k = 0; k < top; k++)
            {
                const int prime = dropped_first + k;
                Data64 x =
                    OPERATOR_GPU_64::reduce_forced(rounded, modulus[prime]);
                x = OPERATOR_GPU_64::sub(x, half_mod[location + prime],
                                         modulus[prime]);
                x = OPERATOR_GPU_64::sub(last[k], x, modulus[prime]);
                last[k] = OPERATOR_GPU_64::mult(x, inverse[location + prime],
                                                modulus[prime]);
            }
            polys[(size_t(top) << n_power) + idx] = rounded;
            location += location_step - 1 - step;
        }
    }

    // Product of the inverses of the dropped primes modulo the prime of limb.
    __device__ __forceinline__ Data64
    divide_round_lastq_scale(const Data64* inverse, int limb, int dropped_count,
                             int location_step, const Modulus64& q)
    {
        Data64 v = inverse[limb];
        int location = 0;
        for (int step = 1; step < dropped_count; step++)
        {
            location += location_step - step;
            v = OPERATOR_GPU_64::mult(v, inverse[location + limb], q);
        }
        return v;
    }

    /**
     * @brief The constants of the ModDown steps for the prime q of one limb.
     */
    struct DivideRoundConstants
    {
        /// half_mod of each step.
        Data64 half_mod[kMaxDroppedPrimes];
        /// Inverse of the dropped prime of each step modulo q.
        Data64 inverse[kMaxDroppedPrimes];
        /// Shoup constants of inverse.
        Data64 inverse_shoup[kMaxDroppedPrimes];
        /// floor(2^64 / q), for reductions modulo q.
        Data64 reduce_shoup;
    };

    // Fills constants for limb (prime q) in the first dropped_count + 1
    // threads of the block, followed by a block barrier, and returns them.
    // With one dropped prime it returns nullptr and the steps use the
    // tables.
    __device__ __forceinline__ const DivideRoundConstants*
    divide_round_lastq_constants(DivideRoundConstants& constants, int limb,
                                 Data64 q, const Data64* half_mod,
                                 const Data64* inverse, int dropped_count,
                                 int location_step)
    {
        if (dropped_count == 1)
        {
            return nullptr;
        }
        const int thread = threadIdx.y * blockDim.x + threadIdx.x;
        if (thread < dropped_count)
        {
            const int location = thread * (location_step - 1) -
                                 ((thread * (thread - 1)) >> 1) + limb;
            const Data64 w = inverse[location];
            constants.half_mod[thread] = half_mod[location];
            constants.inverse[thread] = w;
            constants.inverse_shoup[thread] =
                Data64((static_cast<unsigned __int128>(w) << 64) / q);
        }
        else if (thread == dropped_count)
        {
            constants.reduce_shoup = ~Data64(0) / q;
        }
        __syncthreads();
        return &constants;
    }

    // x mod q, by the Shoup constant of 1 if constants are given.
    __device__ __forceinline__ Data64 divide_round_lastq_reduce(
        Data64 x, const Modulus64& q, const DivideRoundConstants* constants)
    {
        return constants ? shoup_mult(x, 1, constants->reduce_shoup, q.value)
                         : OPERATOR_GPU_64::reduce_forced(x, q);
    }

    // The ModDown steps applied to value at coefficient j of limb (prime
    // q), from the rounded dropped limbs polys of one component (coefficient
    // form); with value 0 the rounding term of the limb. Uses constants if
    // given, else half_mod and inverse.
    template <int LogN>
    __device__ __forceinline__ Data64 divide_round_lastq_steps(
        Data64 value, const Data64* polys, int j, int limb, const Modulus64& q,
        const DivideRoundConstants* constants, const Data64* half_mod,
        const Data64* inverse, int dropped_count, int location_step)
    {
        if (constants)
        {
            for (int step = 0; step < dropped_count; step++)
            {
                const int top = dropped_count - 1 - step;
                Data64 x = divide_round_lastq_reduce(
                    polys[(size_t(top) << LogN) + j], q, constants);
                x = OPERATOR_GPU_64::sub(x, constants->half_mod[step], q);
                x = OPERATOR_GPU_64::sub(value, x, q);
                value = shoup_mult(x, constants->inverse[step],
                                   constants->inverse_shoup[step], q.value);
            }
            return value;
        }
        int location = 0;
        for (int step = 0; step < dropped_count; step++)
        {
            const int top = dropped_count - 1 - step;
            Data64 x = OPERATOR_GPU_64::reduce_forced(
                polys[(size_t(top) << LogN) + j], q);
            x = OPERATOR_GPU_64::sub(x, half_mod[location + limb], q);
            x = OPERATOR_GPU_64::sub(value, x, q);
            value = OPERATOR_GPU_64::mult(x, inverse[location + limb], q);
            location += location_step - 1 - step;
        }
        return value;
    }

    // Coefficient offset (limb << LogN + j) of component c of the ciphertext
    // that ModDown adds: ct (component_stride apart), or with ct2 the c0 and
    // c1 of the product ct * ct2 (NTT domain).
    __device__ __forceinline__ Data64 divide_round_lastq_addend(
        const Data64* ct, const Data64* ct2, int component, size_t offset,
        size_t component_stride, const Modulus64& q)
    {
        if (!ct2)
        {
            return ct[component * component_stride + offset];
        }
        const Data64 a0 = ct[offset];
        const Data64 b0 = ct2[offset];
        if (component == 0)
        {
            return OPERATOR_GPU_64::mult(a0, b0, q);
        }
        return OPERATOR_GPU_64::add(
            OPERATOR_GPU_64::mult(a0, ct2[offset + component_stride], q),
            OPERATOR_GPU_64::mult(ct[offset + component_stride], b0, q), q);
    }

    // 2 * value if doubled, plus constant (if given) in component 0.
    __device__ __forceinline__ Data64 divide_round_lastq_double(
        Data64 value, bool doubled, const Data64* constant, int component,
        int limb, const Modulus64& q)
    {
        if (doubled)
        {
            value = OPERATOR_GPU_64::add(value, value, q);
        }
        if (constant && component == 0)
        {
            value = OPERATOR_GPU_64::add(value, constant[limb], q);
        }
        return value;
    }

    // The rounding term of limb i of component c (block z = c * count + i,
    // or 2 * i + c with limb_major):
    // ModDown applied to 0, which depends only on the dropped limbs, and its
    // first NTT stage. ModDown is affine in the limb, so the result is
    // input_i * V_i plus this term (see the divide kernel); a given error
    // (coefficient form, layout of the input) adds error_i * V_i. With
    // OnePrime the term is t_i = [x + half]_{q_i} - half_mod_i - error_i and
    // the divide kernel computes (input_i - t_i) * inverse_i instead. With
    // term_scale != 0 the term is multiplied by term_scale (BGV), and with
    // message (BGV, n values modulo t = term_scale) its centered lift is
    // added to the term of component 0.
    template <int LogN, bool OnePrime>
    __global__ void divide_round_lastq_ntt_convert_kernel(
        const Data64* rounded, const Data64* error, Data64* output,
        const Data64* ntt_table, Modulus64* modulus, const Data64* half_mod,
        const Data64* inverse, int dropped_count, int location_step, int count,
        int stride, bool limb_major, Data64 term_scale, const Data64* message,
        int dropped_first)
    {
        using NTT = FusedNTT<LogN>;
        using Stage = typename NTT::ForwardFirst;
        Data64* shared_memory = Stage::shared_memory();

        const int component = limb_major ? blockIdx.z % 2 : blockIdx.z / count;
        const int limb = limb_major ? blockIdx.z / 2 : blockIdx.z % count;
        const Modulus64 q = modulus[limb];
        const Data64* polys =
            rounded + ((size_t(component) * dropped_count) << LogN);
        const Data64* error_poly =
            error ? error + ((size_t(component) * stride + limb) << LogN)
                  : nullptr;
        const Data64 v =
            (!OnePrime && error_poly)
                ? divide_round_lastq_scale(inverse, limb, dropped_count,
                                           location_step, q)
                : 0;
        __shared__ DivideRoundConstants storage;
        const DivideRoundConstants* constants =
            OnePrime
                ? nullptr
                : divide_round_lastq_constants(storage, limb, q.value, half_mod,
                                               inverse, dropped_count,
                                               location_step);

        const gpuntt::ThreadEntries entries = Stage().entries();
#pragma unroll
        for (int e = 0; e < gpuntt::ThreadEntries::count; e++)
        {
            const int j = NTT::coefficient(entries, e);
            Data64 value;
            if constexpr (OnePrime)
            {
                value = OPERATOR_GPU_64::reduce_forced(polys[j], q);
                value = OPERATOR_GPU_64::sub(value, half_mod[limb], q);
                if (error_poly)
                {
                    value = OPERATOR_GPU_64::sub(value, error_poly[j], q);
                }
            }
            else
            {
                value = divide_round_lastq_steps<LogN>(
                    0, polys, j, limb, q, constants, half_mod, inverse,
                    dropped_count, location_step);
                if (error_poly)
                {
                    value = OPERATOR_GPU_64::add(
                        OPERATOR_GPU_64::mult(error_poly[j], v, q), value, q);
                }
            }
            if (term_scale != 0)
            {
                value = OPERATOR_GPU_64::mult(value, term_scale, q);
                if (message && component == 0)
                {
                    // In the NTT, (input - t * term) * V or input * V +
                    // t * term gets the lifted message added; with OnePrime
                    // the divide kernel multiplies by V, so the message is
                    // subtracted as a multiple of the dropped prime.
                    const Data64 m = message[j];
                    Data64 lifted = (m > (term_scale >> 1))
                                        ? q.value - (term_scale - m)
                                        : m;
                    if constexpr (OnePrime)
                    {
                        const Data64 p = OPERATOR_GPU_64::reduce_forced(
                            modulus[dropped_first].value, q);
                        lifted = OPERATOR_GPU_64::sub(
                            0, OPERATOR_GPU_64::mult(lifted, p, q), q);
                    }
                    value = OPERATOR_GPU_64::add(value, lifted, q);
                }
            }
            shared_memory[entries.position[e]] = value;
        }

        Stage().execute(shared_memory, ntt_table + (size_t(limb) << LogN), q);
        Stage().store(shared_memory, output);
    }

    // Last NTT stage of the rounding term and the result
    // output_i = input_i * V_i + term_i (+ ct_i, see
    // divide_round_lastq_addend), with V_i the product of the inverses of the
    // dropped primes modulo q_i. With Permute the result is permuted by the
    // automorphism whose inverse is galois_elt_inverse. The blocks are those
    // of the convert kernel, limb-major with ct2 so that the two components
    // of a limb read the operands of the product together.
    template <int LogN, bool OnePrime, bool Permute>
    __global__ void divide_round_lastq_ntt_divide_kernel(
        Data64* converted, const Data64* input, const Data64* ct,
        const Data64* ct2, Data64* output, const Data64* ntt_table,
        Modulus64* modulus, const Data64* inverse, int dropped_count,
        int location_step, int count, int stride, int ct_components,
        int galois_elt_inverse)
    {
        using NTT = FusedNTT<LogN>;
        using Stage = typename NTT::ForwardLast;
        Data64* shared_memory = Stage::shared_memory();

        const bool limb_major = (ct2 != nullptr);
        const int component = limb_major ? blockIdx.z % 2 : blockIdx.z / count;
        const int limb = limb_major ? blockIdx.z / 2 : blockIdx.z % count;
        const Modulus64 q = modulus[limb];

        Stage().load(shared_memory, converted, q);
        Stage().execute(shared_memory, ntt_table + (size_t(limb) << LogN), q);

        const Data64 v =
            OnePrime ? inverse[limb]
                     : divide_round_lastq_scale(inverse, limb, dropped_count,
                                                location_step, q);

        const Data64* input_poly =
            input + ((size_t(component) * stride + limb) << LogN);
        const bool add_ct = component < ct_components;
        Data64* output_poly =
            output + ((size_t(component) * count + limb) << LogN);

        const gpuntt::ThreadEntries entries = Stage().entries();
#pragma unroll
        for (int e = 0; e < gpuntt::ThreadEntries::count; e++)
        {
            const int j = NTT::coefficient(entries, e);
            Data64 value;
            if constexpr (OnePrime)
            {
                value = OPERATOR_GPU_64::sub(
                    input_poly[j], shared_memory[entries.position[e]], q);
                value = OPERATOR_GPU_64::mult(value, v, q);
            }
            else
            {
                value = OPERATOR_GPU_64::mult(input_poly[j], v, q);
                value = OPERATOR_GPU_64::add(
                    value, shared_memory[entries.position[e]], q);
            }
            if (add_ct)
            {
                value = OPERATOR_GPU_64::add(
                    divide_round_lastq_addend(ct, ct2, component,
                                              (size_t(limb) << LogN) + j,
                                              size_t(count) << LogN, q),
                    value, q);
            }

            const int destination =
                Permute ? automorphism_destination(j, galois_elt_inverse, LogN)
                        : j;
            output_poly[destination] = value;
        }
    }

    // First INTT stage of ModDown with rescaling: the dropped limbs (block
    // z = c * dropped_count + k, as
    // divide_round_lastq_ntt_inverse_first_kernel) and limb count - 1 of the
    // result without its rounding term, input * V + addend (block z = 2 *
    // dropped_count + c), with the doubling and constant of the result.
    template <int LogN>
    __global__ void divide_round_lastq_rescale_inverse_first_kernel(
        const Data64* input, const Data64* ct, const Data64* ct2,
        Data64* output, const Data64* intt_table, Modulus64* modulus,
        const Data64* inverse, bool doubled, const Data64* constant,
        int dropped_first, int dropped_count, int location_step, int count,
        int stride)
    {
        using NTT = FusedNTT<LogN>;
        using Stage = typename NTT::InverseFirst;
        Data64* shared_memory = Stage::shared_memory();

        int prime;
        if (int(blockIdx.z) < 2 * dropped_count)
        {
            const int component = blockIdx.z / dropped_count;
            const int k = blockIdx.z % dropped_count;
            prime = dropped_first + k;
            NTT::template load<Stage>(
                shared_memory,
                input +
                    ((size_t(component) * stride + stride - dropped_count + k)
                     << LogN));
        }
        else
        {
            const int component = blockIdx.z - 2 * dropped_count;
            prime = count - 1;
            const Modulus64 q = modulus[prime];
            const Data64 v = divide_round_lastq_scale(
                inverse, prime, dropped_count, location_step, q);
            const Data64* input_poly =
                input + ((size_t(component) * stride + prime) << LogN);
            const gpuntt::ThreadEntries entries = Stage().entries();
#pragma unroll
            for (int e = 0; e < gpuntt::ThreadEntries::count; e++)
            {
                const int j = NTT::coefficient(entries, e);
                const Data64 value = OPERATOR_GPU_64::add(
                    OPERATOR_GPU_64::mult(input_poly[j], v, q),
                    divide_round_lastq_addend(ct, ct2, component,
                                              (size_t(prime) << LogN) + j,
                                              size_t(count) << LogN, q),
                    q);
                shared_memory[entries.position[e]] = divide_round_lastq_double(
                    value, doubled, constant, component, prime, q);
            }
        }
        Stage().execute(shared_memory, intt_table + (size_t(prime) << LogN),
                        modulus[prime]);
        Stage().store(shared_memory, output);
    }

    // Last INTT stage of limb count - 1 of the ModDown result (block z = c),
    // plus its rounding term (doubled if doubled), stored rounded for the
    // rescaling: [x + rescale_half]_q in place.
    template <int LogN>
    __global__ void divide_round_lastq_rescale_last_kernel(
        Data64* last, const Data64* rounded, const Data64* intt_table,
        Modulus64* modulus, const Data64* n_inverse, const Data64* half_mod,
        const Data64* inverse, const Data64* rescale_half, bool doubled,
        int dropped_count, int location_step, int count)
    {
        using NTT = FusedNTT<LogN>;
        using Stage = typename NTT::InverseLast;
        Data64* shared_memory = Stage::shared_memory();

        const int component = blockIdx.z;
        const int limb = count - 1;
        const Modulus64 q = modulus[limb];
        Stage().load(shared_memory, last, q);
        Stage().execute(shared_memory, intt_table + (size_t(limb) << LogN), q);

        const Data64* polys =
            rounded + ((size_t(component) * dropped_count) << LogN);
        Data64* poly = last + (size_t(component) << LogN);
        __shared__ DivideRoundConstants storage;
        const DivideRoundConstants* constants =
            divide_round_lastq_constants(storage, limb, q.value, half_mod,
                                         inverse, dropped_count, location_step);
        const gpuntt::ThreadEntries entries = Stage().entries();
#pragma unroll
        for (int e = 0; e < gpuntt::ThreadEntries::count; e++)
        {
            const int j = NTT::coefficient(entries, e);
            Data64 x = OPERATOR_GPU_64::mult(shared_memory[entries.position[e]],
                                             n_inverse[limb], q);
            const Data64 term = divide_round_lastq_steps<LogN>(
                0, polys, j, limb, q, constants, half_mod, inverse,
                dropped_count, location_step);
            x = OPERATOR_GPU_64::add(
                x,
                divide_round_lastq_double(term, doubled, nullptr, component,
                                          limb, q),
                q);
            poly[j] = OPERATOR_GPU_64::add(x, rescale_half[0], q);
        }
    }

    // The rounding terms of ModDown (doubled if doubled) and of the
    // rescaling for limb i of component c (block z = 2 * i + c) and their
    // first NTT stage.
    template <int LogN>
    __global__ void divide_round_lastq_rescale_convert_kernel(
        const Data64* rounded, const Data64* last, Data64* output,
        const Data64* ntt_table, Modulus64* modulus, const Data64* half_mod,
        const Data64* inverse, const Data64* rescale_half_mod, bool doubled,
        int dropped_count, int location_step, int count)
    {
        using NTT = FusedNTT<LogN>;
        using Stage = typename NTT::ForwardFirst;
        Data64* shared_memory = Stage::shared_memory();

        const int component = blockIdx.z % 2;
        const int limb = blockIdx.z / 2;
        const Modulus64 q = modulus[limb];
        const Data64* polys =
            rounded + ((size_t(component) * dropped_count) << LogN);
        const Data64* last_poly = last + (size_t(component) << LogN);
        __shared__ DivideRoundConstants storage;
        const DivideRoundConstants* constants =
            divide_round_lastq_constants(storage, limb, q.value, half_mod,
                                         inverse, dropped_count, location_step);

        const gpuntt::ThreadEntries entries = Stage().entries();
#pragma unroll
        for (int e = 0; e < gpuntt::ThreadEntries::count; e++)
        {
            const int j = NTT::coefficient(entries, e);
            Data64 r = divide_round_lastq_reduce(last_poly[j], q, constants);
            r = OPERATOR_GPU_64::sub(r, rescale_half_mod[limb], q);
            const Data64 term = divide_round_lastq_steps<LogN>(
                0, polys, j, limb, q, constants, half_mod, inverse,
                dropped_count, location_step);
            shared_memory[entries.position[e]] = OPERATOR_GPU_64::sub(
                divide_round_lastq_double(term, doubled, nullptr, component,
                                          limb, q),
                r, q);
        }

        Stage().execute(shared_memory, ntt_table + (size_t(limb) << LogN), q);
        Stage().store(shared_memory, output);
    }

    // Last NTT stage of the rounding terms and the result
    // output_i = (input_i * V_i + addend_i + term_i) * rescale_inverse_i
    // (count - 1 limbs per component), with the doubling and constant of the
    // result applied to input_i * V_i + addend_i, or with after_rescale to
    // output_i.
    template <int LogN>
    __global__ void divide_round_lastq_rescale_divide_kernel(
        Data64* converted, const Data64* input, const Data64* ct,
        const Data64* ct2, Data64* output, const Data64* ntt_table,
        Modulus64* modulus, const Data64* inverse,
        const Data64* rescale_inverse, bool doubled, const Data64* constant,
        bool after_rescale, int dropped_count, int location_step, int count,
        int stride)
    {
        using NTT = FusedNTT<LogN>;
        using Stage = typename NTT::ForwardLast;
        Data64* shared_memory = Stage::shared_memory();

        const int kept = count - 1;
        const int component = blockIdx.z % 2;
        const int limb = blockIdx.z / 2;
        const Modulus64 q = modulus[limb];

        Stage().load(shared_memory, converted, q);
        Stage().execute(shared_memory, ntt_table + (size_t(limb) << LogN), q);

        const Data64 v = divide_round_lastq_scale(inverse, limb, dropped_count,
                                                  location_step, q);
        const Data64 w = rescale_inverse[limb];
        const Data64* input_poly =
            input + ((size_t(component) * stride + limb) << LogN);
        Data64* output_poly =
            output + ((size_t(component) * kept + limb) << LogN);

        const gpuntt::ThreadEntries entries = Stage().entries();
#pragma unroll
        for (int e = 0; e < gpuntt::ThreadEntries::count; e++)
        {
            const int j = NTT::coefficient(entries, e);
            Data64 value = OPERATOR_GPU_64::add(
                OPERATOR_GPU_64::mult(input_poly[j], v, q),
                divide_round_lastq_addend(ct, ct2, component,
                                          (size_t(limb) << LogN) + j,
                                          size_t(count) << LogN, q),
                q);
            if (!after_rescale)
            {
                value = divide_round_lastq_double(value, doubled, constant,
                                                  component, limb, q);
            }
            value = OPERATOR_GPU_64::add(value,
                                         shared_memory[entries.position[e]], q);
            value = OPERATOR_GPU_64::mult(value, w, q);
            if (after_rescale)
            {
                value = divide_round_lastq_double(value, doubled, constant,
                                                  component, limb, q);
            }
            output_poly[j] = value;
        }
    }

    // Last INTT stage of the dropped limbs of input (2 x (count +
    // dropped_count) limbs after the first INTT stage) to dropped (block
    // z = c * dropped_count + k), plus those of error (coefficient form) if
    // given. With one dropped prime the limb is stored rounded, [x + half]_p.
    template <int LogN>
    __global__ void divide_round_lastq_intt_dropped_kernel(
        const Data64* input, const Data64* error, Data64* dropped,
        const Data64* intt_table, Modulus64* modulus, const Data64* n_inverse,
        const Data64* half, int dropped_first, int dropped_count, int count)
    {
        using NTT = FusedNTT<LogN>;
        using Stage = typename NTT::InverseLast;
        Data64* shared_memory = Stage::shared_memory();

        const int component = blockIdx.z / dropped_count;
        const int k = blockIdx.z % dropped_count;
        const int prime = dropped_first + k;
        const Modulus64 p = modulus[prime];
        NTT::template load<Stage>(
            shared_memory,
            input + ((size_t(component) * (count + dropped_count) + count + k)
                     << LogN));
        Stage().execute(shared_memory, intt_table + (size_t(prime) << LogN), p);

        const Data64 p_n_inverse = n_inverse[prime];
        const Data64 half_p = (dropped_count == 1) ? half[0] : 0;
        const Data64* error_poly =
            error
                ? error +
                      ((size_t(component) * (count + dropped_count) + count + k)
                       << LogN)
                : nullptr;
        Data64* poly = dropped + (size_t(blockIdx.z) << LogN);
        const gpuntt::ThreadEntries entries = Stage().entries();
#pragma unroll
        for (int e = 0; e < gpuntt::ThreadEntries::count; e++)
        {
            Data64 x = OPERATOR_GPU_64::mult(shared_memory[entries.position[e]],
                                             p_n_inverse, p);
            if (error_poly)
            {
                x = OPERATOR_GPU_64::add(
                    x, error_poly[NTT::coefficient(entries, e)], p);
            }
            if (dropped_count == 1)
            {
                x = OPERATOR_GPU_64::add(x, half_p, p);
            }
            poly[NTT::coefficient(entries, e)] = x;
        }
    }

    // Last INTT stage of limb i of component c (block z = c * count + i) and
    // ModDown in coefficient form from the rounded dropped limbs, with the
    // steps of divide_round_lastq_ntt_round_kernel (error, if given, added
    // before), plus limb i of ct for the first ct_components
    // components and the scaled plaintext in component 0. With Permute
    // coefficient j goes to j * galois_elt mod N, negated when
    // j * galois_elt mod 2N >= N.
    template <int LogN, bool Permute>
    __global__ void divide_round_lastq_intt_kernel(
        const Data64* input, const Data64* error, const Data64* rounded,
        const Data64* ct, Data64* output, const Data64* intt_table,
        Modulus64* modulus, const Data64* n_inverse, const Data64* half_mod,
        const Data64* inverse, BFVScaledPlaintext plain, int dropped_count,
        int location_step, int count, int ct_components, int galois_elt)
    {
        using NTT = FusedNTT<LogN>;
        using Stage = typename NTT::InverseLast;
        Data64* shared_memory = Stage::shared_memory();

        const int component = blockIdx.z / count;
        const int limb = blockIdx.z % count;
        const Modulus64 q = modulus[limb];
        NTT::template load<Stage>(
            shared_memory,
            input +
                ((size_t(component) * (count + dropped_count) + limb) << LogN));
        Stage().execute(shared_memory, intt_table + (size_t(limb) << LogN), q);

        const Data64 q_n_inverse = n_inverse[limb];
        const Data64* polys =
            rounded + ((size_t(component) * dropped_count) << LogN);
        const bool add_ct = component < ct_components;
        const Data64* ct_poly =
            add_ct ? ct + ((size_t(component) * count + limb) << LogN)
                   : nullptr;
        Data64* output_poly =
            output + ((size_t(component) * count + limb) << LogN);
        const Data64* error_poly =
            error
                ? error + ((size_t(component) * (count + dropped_count) + limb)
                           << LogN)
                : nullptr;
        const bool add_plain = (component == 0) && plain.message;
        __shared__ DivideRoundConstants storage;
        const DivideRoundConstants* constants =
            divide_round_lastq_constants(storage, limb, q.value, half_mod,
                                         inverse, dropped_count, location_step);

        const gpuntt::ThreadEntries entries = Stage().entries();
#pragma unroll
        for (int e = 0; e < gpuntt::ThreadEntries::count; e++)
        {
            const int j = NTT::coefficient(entries, e);
            Data64 value = OPERATOR_GPU_64::mult(
                shared_memory[entries.position[e]], q_n_inverse, q);
            if (error_poly)
            {
                value = OPERATOR_GPU_64::add(value, error_poly[j], q);
            }
            value = divide_round_lastq_steps<LogN>(
                value, polys, j, limb, q, constants, half_mod, inverse,
                dropped_count, location_step);
            if (add_ct)
            {
                value = OPERATOR_GPU_64::add(ct_poly[j], value, q);
            }
            if (add_plain)
            {
                // m * floor(q/t) plus the rounding fix of m * (Q mod t) / t.
                const Data64 message = plain.message[j];
                Data64 fix = message * plain.Q_mod_t;
                fix = fix + plain.upper_threshold;
                fix = int(fix / plain.plain_modulus.value);
                Data64 scaled = OPERATOR_GPU_64::mult(
                    message, plain.coeffdiv_plain[limb], q);
                scaled = OPERATOR_GPU_64::add(scaled, fix, q);
                value = OPERATOR_GPU_64::add(value, scaled, q);
            }

            int destination = j;
            if constexpr (Permute)
            {
                const unsigned int index_raw =
                    unsigned(j) * unsigned(galois_elt);
                destination = int(index_raw & (NTT::n - 1));
                if ((index_raw >> LogN) & 1)
                {
                    value = q.value - value;
                }
            }
            output_poly[destination] = value;
        }
    }

    void divide_round_lastq_ntt(
        const Data64* input, const Data64* error, const Data64* ct,
        const Data64* ct2, Data64* output, Data64* temp,
        const Data64* ntt_table, const Data64* intt_table, Modulus64* modulus,
        const Data64* n_inverse, const Data64* half, const Data64* half_mod,
        const Data64* inverse, int dropped_first, int dropped_count,
        int location_step, int count, int stride, int ct_components,
        int galois_elt_inverse, int n_power, cudaStream_t stream,
        Data64 plain_modulus, const Data64* message)
    {
        if (dropped_count < 1 || dropped_count > kMaxDroppedPrimes)
        {
            throw std::invalid_argument(
                "ModDown supports 1 to 15 dropped primes");
        }
        dispatch_ring_size(
            n_power,
            [&](auto log_n)
            {
                constexpr int LogN = decltype(log_n)::value;
                using NTT = FusedNTT<LogN>;
                Data64* dropped = temp;
                Data64* converted = temp + (size_t(2 * dropped_count) << LogN);

                launch_stage<typename NTT::InverseFirst>(
                    divide_round_lastq_ntt_inverse_first_kernel<LogN>,
                    2 * dropped_count, stream, input, dropped, intt_table,
                    modulus, dropped_first, dropped_count, stride);
                HEONGPU_CUDA_CHECK(cudaGetLastError());

                launch_stage<typename NTT::InverseLast>(
                    divide_round_lastq_ntt_inverse_last_kernel<LogN>,
                    2 * dropped_count, stream, dropped, error, intt_table,
                    modulus, n_inverse, half, dropped_first, dropped_count,
                    stride);
                HEONGPU_CUDA_CHECK(cudaGetLastError());

                if (dropped_count > 1)
                {
                    divide_round_lastq_ntt_round_kernel<<<dim3(NTT::n >> 8, 2),
                                                          256, 0, stream>>>(
                        dropped, modulus, half, half_mod, inverse,
                        dropped_first, dropped_count, location_step, LogN);
                    HEONGPU_CUDA_CHECK(cudaGetLastError());
                }

                auto finish = [&](auto one_prime)
                {
                    constexpr bool OnePrime = decltype(one_prime)::value;
                    launch_stage<typename NTT::ForwardFirst>(
                        divide_round_lastq_ntt_convert_kernel<LogN, OnePrime>,
                        2 * count, stream, dropped, error, converted, ntt_table,
                        modulus, half_mod, inverse, dropped_count,
                        location_step, count, stride, ct2 != nullptr,
                        plain_modulus, message, dropped_first);
                    HEONGPU_CUDA_CHECK(cudaGetLastError());

                    if (galois_elt_inverse != 0)
                    {
                        launch_stage<typename NTT::ForwardLast>(
                            divide_round_lastq_ntt_divide_kernel<LogN, OnePrime,
                                                                 true>,
                            2 * count, stream, converted, input, ct, ct2,
                            output, ntt_table, modulus, inverse, dropped_count,
                            location_step, count, stride, ct_components,
                            galois_elt_inverse);
                    }
                    else
                    {
                        launch_stage<typename NTT::ForwardLast>(
                            divide_round_lastq_ntt_divide_kernel<LogN, OnePrime,
                                                                 false>,
                            2 * count, stream, converted, input, ct, ct2,
                            output, ntt_table, modulus, inverse, dropped_count,
                            location_step, count, stride, ct_components, 0);
                    }
                    HEONGPU_CUDA_CHECK(cudaGetLastError());
                };
                if (dropped_count == 1)
                {
                    finish(std::true_type());
                }
                else
                {
                    finish(std::false_type());
                }
            });
    }

    void divide_round_lastq_rescale_ntt(
        const Data64* input, const Data64* ct, const Data64* ct2,
        Data64* output, Data64* temp, const Data64* ntt_table,
        const Data64* intt_table, Modulus64* modulus, const Data64* n_inverse,
        const Data64* half, const Data64* half_mod, const Data64* inverse,
        const Data64* rescale_half, const Data64* rescale_half_mod,
        const Data64* rescale_inverse, bool doubled, const Data64* constant,
        bool after_rescale, int dropped_first, int dropped_count,
        int location_step, int count, int stride, int n_power,
        cudaStream_t stream)
    {
        if (dropped_count < 1 || dropped_count > kMaxDroppedPrimes || count < 2)
        {
            throw std::invalid_argument(
                "ModDown with rescaling supports 1 to 15 dropped primes and "
                "needs two kept primes");
        }
        dispatch_ring_size(
            n_power,
            [&](auto log_n)
            {
                constexpr int LogN = decltype(log_n)::value;
                using NTT = FusedNTT<LogN>;
                Data64* dropped = temp;
                Data64* last = temp + (size_t(2 * dropped_count) << LogN);
                Data64* converted = last + (size_t(2) << LogN);
                const bool doubled_before = doubled && !after_rescale;
                const Data64* constant_before =
                    after_rescale ? nullptr : constant;

                launch_stage<typename NTT::InverseFirst>(
                    divide_round_lastq_rescale_inverse_first_kernel<LogN>,
                    2 * dropped_count + 2, stream, input, ct, ct2, dropped,
                    intt_table, modulus, inverse, doubled_before,
                    constant_before, dropped_first, dropped_count,
                    location_step, count, stride);
                HEONGPU_CUDA_CHECK(cudaGetLastError());

                launch_stage<typename NTT::InverseLast>(
                    divide_round_lastq_ntt_inverse_last_kernel<LogN>,
                    2 * dropped_count, stream, dropped, nullptr, intt_table,
                    modulus, n_inverse, half, dropped_first, dropped_count,
                    stride);
                HEONGPU_CUDA_CHECK(cudaGetLastError());

                if (dropped_count > 1)
                {
                    divide_round_lastq_ntt_round_kernel<<<dim3(NTT::n >> 8, 2),
                                                          256, 0, stream>>>(
                        dropped, modulus, half, half_mod, inverse,
                        dropped_first, dropped_count, location_step, LogN);
                    HEONGPU_CUDA_CHECK(cudaGetLastError());
                }

                launch_stage<typename NTT::InverseLast>(
                    divide_round_lastq_rescale_last_kernel<LogN>, 2, stream,
                    last, dropped, intt_table, modulus, n_inverse, half_mod,
                    inverse, rescale_half, doubled_before, dropped_count,
                    location_step, count);
                HEONGPU_CUDA_CHECK(cudaGetLastError());

                launch_stage<typename NTT::ForwardFirst>(
                    divide_round_lastq_rescale_convert_kernel<LogN>,
                    2 * (count - 1), stream, dropped, last, converted,
                    ntt_table, modulus, half_mod, inverse, rescale_half_mod,
                    doubled_before, dropped_count, location_step, count);
                HEONGPU_CUDA_CHECK(cudaGetLastError());

                launch_stage<typename NTT::ForwardLast>(
                    divide_round_lastq_rescale_divide_kernel<LogN>,
                    2 * (count - 1), stream, converted, input, ct, ct2, output,
                    ntt_table, modulus, inverse, rescale_inverse, doubled,
                    constant, after_rescale, dropped_count, location_step,
                    count, stride);
                HEONGPU_CUDA_CHECK(cudaGetLastError());
            });
    }

    // Digit limbs per block of decompose_ntt_first_kernel with partial
    // products: at least two, and as many as keep enough blocks for the
    // device.
    template <typename Stage> int decompose_group(int batch, int extended)
    {
        const dim3 grid = Stage::grid(1);
        const long blocks = long(grid.x) * grid.y * batch;
        const long target = long(multiprocessor_count()) * 32;
        return int(std::max(std::min(2L, long(extended)),
                            std::min<long>(extended, blocks / target)));
    }

    // Calls f(std::integral_constant<int, C>()) for C = primes clamped to
    // 2 to kMaxCachedDigitPrimes.
    template <typename F> void dispatch_cached_primes(int primes, F&& f)
    {
        switch (std::max(2, std::min(primes, kMaxCachedDigitPrimes)))
        {
            case 2:
                f(std::integral_constant<int, 2>());
                break;
            case 3:
                f(std::integral_constant<int, 3>());
                break;
            case 4:
                f(std::integral_constant<int, 4>());
                break;
            case 5:
                f(std::integral_constant<int, 5>());
                break;
            case 6:
                f(std::integral_constant<int, 6>());
                break;
            case 7:
                f(std::integral_constant<int, 7>());
                break;
            default:
                f(std::integral_constant<int, 8>());
                break;
        }
    }

    void decompose_ntt(const Data64* c1, Data64* digits,
                       const Data64* ntt_table, Modulus64* modulus,
                       const DecompositionTables& tables, int digit_count,
                       int count, int extended, int depth, bool last_stage,
                       int n_power, cudaStream_t stream)
    {
        dispatch_ring_size(
            n_power,
            [&](auto log_n)
            {
                constexpr int LogN = decltype(log_n)::value;
                using NTT = FusedNTT<LogN>;
                const int batch = digit_count * extended;
                const int group =
                    tables.base_change_matrix
                        ? decompose_group<typename NTT::ForwardFirst>(batch,
                                                                      extended)
                        : 1;
                const int grouped =
                    digit_count * ((extended + group - 1) / group);
                if (!tables.base_change_matrix)
                {
                    launch_stage<typename NTT::ForwardFirst>(
                        decompose_ntt_first_kernel<LogN, true, 1>, grouped,
                        stream, c1, nullptr, digits, ntt_table, modulus,
                        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                        count, extended, depth, group);
                }
                else
                {
                    DeviceVector<Data64> partials(
                        (size_t(count + digit_count) << LogN), stream);
                    Data64* overflow =
                        partials.data() + (size_t(count) << LogN);
                    decompose_partials_kernel<<<dim3(NTT::n >> 8, digit_count),
                                                256, 0, stream>>>(
                        c1, partials.data(), overflow, modulus, tables.Mi_inv,
                        tables.I_j, tables.I_location, LogN);
                    HEONGPU_CUDA_CHECK(cudaGetLastError());
                    // Digits have at most P = extended - count primes.
                    dispatch_cached_primes(
                        extended - count,
                        [&](auto cached)
                        {
                            launch_stage<typename NTT::ForwardFirst>(
                                decompose_ntt_first_kernel<
                                    LogN, false, decltype(cached)::value>,
                                grouped, stream, partials.data(), overflow,
                                digits, ntt_table, modulus,
                                tables.base_change_matrix,
                                tables.base_change_matrix_shoup, tables.prod,
                                tables.prod_shoup, tables.I_j,
                                tables.I_location, count, extended, depth,
                                group);
                        });
                }
                HEONGPU_CUDA_CHECK(cudaGetLastError());

                if (last_stage)
                {
                    launch_stage<typename NTT::ForwardLast>(
                        decompose_ntt_last_kernel<LogN>, batch, stream, digits,
                        ntt_table, modulus, count, extended, depth);
                    HEONGPU_CUDA_CHECK(cudaGetLastError());
                }
            });
    }

    void keyswitch_multiply_accumulate_ntt(
        const Data64* digits, const Data64* key, Data64* output,
        const Data64* ntt_table, const Data64* intt_table, Modulus64* modulus,
        int digit_count, int count, int extended, int depth, int key_extended,
        bool digits_complete, bool inverse_first, int n_power,
        cudaStream_t stream)
    {
        dispatch_ring_size(
            n_power,
            [&](auto log_n)
            {
                constexpr int LogN = decltype(log_n)::value;
                using NTT = FusedNTT<LogN>;
                auto accumulate = [&](auto complete, auto inverse)
                {
                    launch_stage<typename NTT::ForwardLast>(
                        keyswitch_multiply_accumulate_ntt_kernel<
                            LogN, decltype(complete)::value,
                            decltype(inverse)::value, false>,
                        extended, stream, digits, key, output, ntt_table,
                        intt_table, modulus, count, extended, depth,
                        digit_count, key_extended, nullptr, 0);
                };
                if (digits_complete && inverse_first)
                {
                    accumulate(std::true_type(), std::true_type());
                }
                else if (digits_complete)
                {
                    accumulate(std::true_type(), std::false_type());
                }
                else if (inverse_first)
                {
                    accumulate(std::false_type(), std::true_type());
                }
                else
                {
                    accumulate(std::false_type(), std::false_type());
                }
                HEONGPU_CUDA_CHECK(cudaGetLastError());
            });
    }

    void divide_round_lastq_intt(const Data64* input, const Data64* error,
                                 const Data64* ct, Data64* output, Data64* temp,
                                 const Data64* intt_table, Modulus64* modulus,
                                 const Data64* n_inverse, const Data64* half,
                                 const Data64* half_mod, const Data64* inverse,
                                 const BFVScaledPlaintext& plain,
                                 int dropped_first, int dropped_count,
                                 int location_step, int count, int components,
                                 int ct_components, int galois_elt, int n_power,
                                 cudaStream_t stream)
    {
        if (dropped_count < 1 || dropped_count > kMaxDroppedPrimes)
        {
            throw std::invalid_argument(
                "ModDown supports 1 to 15 dropped primes");
        }
        dispatch_ring_size(
            n_power,
            [&](auto log_n)
            {
                constexpr int LogN = decltype(log_n)::value;
                using NTT = FusedNTT<LogN>;

                launch_stage<typename NTT::InverseLast>(
                    divide_round_lastq_intt_dropped_kernel<LogN>,
                    components * dropped_count, stream, input, error, temp,
                    intt_table, modulus, n_inverse, half, dropped_first,
                    dropped_count, count);
                HEONGPU_CUDA_CHECK(cudaGetLastError());

                if (dropped_count > 1)
                {
                    divide_round_lastq_ntt_round_kernel<<<
                        dim3(NTT::n >> 8, components), 256, 0, stream>>>(
                        temp, modulus, half, half_mod, inverse, dropped_first,
                        dropped_count, location_step, LogN);
                    HEONGPU_CUDA_CHECK(cudaGetLastError());
                }

                if (galois_elt != 0)
                {
                    launch_stage<typename NTT::InverseLast>(
                        divide_round_lastq_intt_kernel<LogN, true>,
                        components * count, stream, input, error, temp, ct,
                        output, intt_table, modulus, n_inverse, half_mod,
                        inverse, plain, dropped_count, location_step, count,
                        ct_components, galois_elt);
                }
                else
                {
                    launch_stage<typename NTT::InverseLast>(
                        divide_round_lastq_intt_kernel<LogN, false>,
                        components * count, stream, input, error, temp, ct,
                        output, intt_table, modulus, n_inverse, half_mod,
                        inverse, plain, dropped_count, location_step, count,
                        ct_components, 0);
                }
                HEONGPU_CUDA_CHECK(cudaGetLastError());
            });
    }

    void bsgs_baby_steps(const Data64* digits, const Data64* c,
                         const Data64* P_mod_q, const BSGSBabySteps& steps,
                         Modulus64* modulus, int digit_count, int count,
                         int extended, int depth, int key_extended, int n_power,
                         cudaStream_t stream)
    {
        bsgs_baby_step_kernel<<<dim3((1 << n_power) >> 8, extended), 256, 0,
                                stream>>>(digits, c, P_mod_q, steps, modulus,
                                          count, extended, depth, digit_count,
                                          key_extended, n_power);
        HEONGPU_CUDA_CHECK(cudaGetLastError());
    }

    void bsgs_inner_product(const BSGSInnerProduct& inner, Data64* output,
                            bool accumulate, Modulus64* modulus, int count,
                            int extended, int depth, int n_power,
                            cudaStream_t stream)
    {
        bsgs_inner_product_kernel<<<dim3((1 << n_power) >> 8, extended), 256, 0,
                                    stream>>>(inner, output, modulus, count,
                                              extended, depth, accumulate,
                                              n_power);
        HEONGPU_CUDA_CHECK(cudaGetLastError());
    }

    void bsgs_inner_product_intt(const BSGSInnerProduct& inner, Data64* u0,
                                 Data64* u1, const Data64* intt_table,
                                 Modulus64* modulus, int count, int extended,
                                 int depth, int n_power, cudaStream_t stream)
    {
        dispatch_ring_size(n_power,
                           [&](auto log_n)
                           {
                               constexpr int LogN = decltype(log_n)::value;
                               using NTT = FusedNTT<LogN>;
                               launch_stage<typename NTT::InverseFirst>(
                                   bsgs_inner_product_intt_kernel<LogN>,
                                   extended, stream, inner, u0, u1, intt_table,
                                   modulus, count, extended, depth);
                               HEONGPU_CUDA_CHECK(cudaGetLastError());
                           });
    }

    void keyswitch_multiply_accumulate_rotate_ntt(
        const Data64* digits, const Data64* key, Data64* accumulator,
        const Data64* addend, int galois_elt_inverse, const Data64* ntt_table,
        Modulus64* modulus, int digit_count, int count, int extended, int depth,
        int key_extended, int n_power, cudaStream_t stream)
    {
        dispatch_ring_size(
            n_power,
            [&](auto log_n)
            {
                constexpr int LogN = decltype(log_n)::value;
                using NTT = FusedNTT<LogN>;
                launch_stage<typename NTT::ForwardLast>(
                    keyswitch_multiply_accumulate_ntt_kernel<LogN, false, false,
                                                             true>,
                    extended, stream, digits, key, accumulator, ntt_table,
                    nullptr, modulus, count, extended, depth, digit_count,
                    key_extended, addend, galois_elt_inverse);
                HEONGPU_CUDA_CHECK(cudaGetLastError());
            });
    }

} // namespace heongpu