// Copyright 2026 Alişah Özcan
// Copyright 2026 enCRYPTON-Labs
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#include <heongpu/kernel/ntt_fusion.cuh>
#include <heongpu/kernel/switchkey.cuh>
#include <heongpu/kernel/multiplication.cuh>
#include <heongpu/kernel/encryption.cuh>
#include <heongpu/kernel/encoding.cuh>
#include <heongpu/util/devicevector.cuh>
#include <heongpu/util/util.cuh>

namespace heongpu
{
    // Product with a constant w modulo q by Shoup's method, with
    // shoup = floor(w * 2^64 / q). The result is canonical, so it equals that
    // of OPERATOR_GPU_64::mult for any x < 2^64 (q below 2^62).
    __device__ __forceinline__ Data64 shoup_mult(Data64 x, Data64 w,
                                                 Data64 shoup, Data64 q)
    {
        const Data64 r = x * w - __umul64hi(x, shoup) * q;
        return (r >= q) ? r - q : r;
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

    // Output limbs per thread in the base conversions of the BFV product.
    constexpr int kConversionGroup = 8;

    // Most input limbs of a base conversion of the BFV product.
    constexpr int kMaxConversionInputs = MAX_BSK_SIZE;

    // Loads rows first, ..., first + kConversionGroup - 1 (of count rows) of
    // matrix and of its Shoup constants (inputs entries per row) into shared
    // memory, entry g * inputs + j.
    __device__ __forceinline__ void
    load_shoup_rows(const Data64* matrix, const Data64* matrix_shoup, int first,
                    int count, int inputs, Data64* shared_values,
                    Data64* shared_shoup)
    {
        const int entries = kConversionGroup * inputs;
        const int thread = threadIdx.x + threadIdx.y * blockDim.x;
        for (int e = thread; e < entries; e += blockDim.x * blockDim.y)
        {
            const bool in_matrix = first + e / inputs < count;
            const size_t location = size_t(first) * inputs + e;
            shared_values[e] = in_matrix ? matrix[location] : 0;
            shared_shoup[e] = in_matrix ? matrix_shoup[location] : 0;
        }
        __syncthreads();
    }

    // Sums x_j * w_gj modulo the moduli of a group of rows (Shoup constants
    // from load_shoup_rows) over the inputs j: polys holds the inputs, one
    // polynomial each, at the coefficient idx.
    __device__ __forceinline__ void
    convert_group(const Data64* polys, int inputs, int idx, int n_power,
                  const Data64* values, const Data64* shoups,
                  const Data64* modulus, Data64* sum)
    {
#pragma unroll
        for (int g = 0; g < kConversionGroup; g++)
        {
            sum[g] = 0;
        }
        for (int j = 0; j < inputs; j++)
        {
            const Data64 x = polys[(size_t(j) << n_power) + idx];
#pragma unroll
            for (int g = 0; g < kConversionGroup; g++)
            {
                const int e = g * inputs + j;
                const Data64 t =
                    sum[g] + shoup_mult(x, values[e], shoups[e], modulus[g]);
                sum[g] = (t >= modulus[g]) ? t - modulus[g] : t;
            }
        }
    }

    // The Bsk limbs of the extended inputs (one thread per coefficient,
    // group of Bsk limbs in block y, input component c in block z; in1 c0,
    // in1 c1, in2 c0, in2 c1): the partial products
    // [x_j * m_tilde * (Q/q_j)^-1]_{q_j} converted to Bsk, and the
    // Montgomery reduction by m_tilde (SmMRq).
    __global__ void bfv_multiplication_extend_kernel(
        const Data64* in1, const Data64* in2, Data64* output,
        BFVMultiplicationTables tables, int n_power)
    {
        __shared__ Data64 values[kConversionGroup * kMaxConversionInputs];
        __shared__ Data64 shoups[kConversionGroup * kMaxConversionInputs];

        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int first = blockIdx.y * kConversionGroup;
        const int c = blockIdx.z;
        const int q_size = tables.q_size;
        const int bsk_size = tables.bsk_size;
        load_shoup_rows(tables.base_change_matrix_bsk,
                        tables.base_change_matrix_bsk_shoup, first, bsk_size,
                        q_size, values, shoups);

        Data64 modulus[kConversionGroup];
        Data64 sum[kConversionGroup];
#pragma unroll
        for (int g = 0; g < kConversionGroup; g++)
        {
            modulus[g] = (first + g < bsk_size)
                             ? tables.bsk_modulus[first + g].value
                             : 1;
            sum[g] = 0;
        }

        const Data64* input =
            ((c >> 1) == 0 ? in1 : in2) + ((size_t(c & 1) * q_size) << n_power);
        const Modulus64 m_tilde = tables.m_tilde;
        Data64 m_tilde_sum = 0;
        for (int j = 0; j < q_size; j++)
        {
            const Modulus64 q = tables.q_modulus[j];
            Data64 x = OPERATOR_GPU_64::mult(
                input[(size_t(j) << n_power) + idx], m_tilde.value, q);
            x = OPERATOR_GPU_64::mult(x, tables.inv_punctured_prod_mod_q[j], q);
            m_tilde_sum = OPERATOR_GPU_64::add(
                m_tilde_sum,
                OPERATOR_GPU_64::mult(
                    OPERATOR_GPU_64::reduce_forced(x, m_tilde),
                    tables.base_change_matrix_m_tilde[j], m_tilde),
                m_tilde);
#pragma unroll
            for (int g = 0; g < kConversionGroup; g++)
            {
                const int e = g * q_size + j;
                const Data64 t =
                    sum[g] + shoup_mult(x, values[e], shoups[e], modulus[g]);
                sum[g] = (t >= modulus[g]) ? t - modulus[g] : t;
            }
        }

        const Data64 r =
            m_tilde.value - OPERATOR_GPU_64::mult(m_tilde_sum,
                                                  tables.inv_prod_q_mod_m_tilde,
                                                  m_tilde);
        const int extended = q_size + bsk_size;
#pragma unroll
        for (int g = 0; g < kConversionGroup; g++)
        {
            const int i = first + g;
            if (i >= bsk_size)
            {
                break;
            }
            const Modulus64 b = tables.bsk_modulus[i];
            Data64 t = r;
            if (t >= (m_tilde.value >> 1))
            {
                t = b.value - m_tilde.value;
                t = OPERATOR_GPU_64::add(t, r, b);
            }
            t = OPERATOR_GPU_64::mult(t, tables.prod_q_mod_bsk[i], b);
            t = OPERATOR_GPU_64::add(sum[g], t, b);
            output[((size_t(c) * extended + q_size + i) << n_power) + idx] =
                OPERATOR_GPU_64::mult(t, tables.inv_m_tilde_mod_bsk[i], b);
        }
    }

    // First NTT stage of the inputs extended to Q * Bsk (block z = c * M + m
    // for limb m of component c, M = q_size + bsk_size): Q limbs are loaded
    // from the inputs, Bsk limbs from output, where
    // bfv_multiplication_extend_kernel put them.
    template <int LogN>
    __global__ void
    bfv_multiplication_ntt_first_kernel(const Data64* in1, const Data64* in2,
                                        Data64* output,
                                        BFVMultiplicationTables tables)
    {
        using NTT = FusedNTT<LogN>;
        using Stage = typename NTT::ForwardFirst;
        Data64* shared_memory = Stage::shared_memory();

        const int q_size = tables.q_size;
        const int extended = q_size + tables.bsk_size;
        const int c = blockIdx.z / extended;
        const int m = blockIdx.z % extended;
        const Modulus64 q = tables.q_bsk_modulus[m];

        if (m < q_size)
        {
            NTT::template load<Stage>(
                shared_memory, ((c >> 1) == 0 ? in1 : in2) +
                                   ((size_t(c & 1) * q_size + m) << LogN));
        }
        else
        {
            Stage().load(shared_memory, output, q);
        }

        Stage().execute(shared_memory,
                        tables.q_bsk_ntt_table + (size_t(m) << LogN), q);
        Stage().store(shared_memory, output);
    }

    // Last NTT stage of the extended inputs (block z = c * M + m).
    template <int LogN>
    __global__ void
    bfv_multiplication_ntt_last_kernel(Data64* data,
                                       BFVMultiplicationTables tables)
    {
        using NTT = FusedNTT<LogN>;
        using Stage = typename NTT::ForwardLast;
        Data64* shared_memory = Stage::shared_memory();

        const int m = blockIdx.z % (tables.q_size + tables.bsk_size);
        const Modulus64 q = tables.q_bsk_modulus[m];
        Stage().load(shared_memory, data, q);
        Stage().execute(shared_memory,
                        tables.q_bsk_ntt_table + (size_t(m) << LogN), q);
        Stage().store(shared_memory, data);
    }

    // Last NTT stage of the four extended inputs of limb m (block z = m),
    // the tensor product d0 = a0 b0, d1 = a0 b1 + a1 b0, d2 = a1 b1 and the
    // first INTT stage of its three components.
    template <int LogN>
    __global__ void
    bfv_multiplication_middle_kernel(const Data64* transformed, Data64* output,
                                     BFVMultiplicationTables tables)
    {
        using NTT = FusedNTT<LogN>;
        using Forward = typename NTT::ForwardLast;
        using Inverse = typename NTT::InverseFirst;
        Data64* shared_memory = Forward::shared_memory();
        constexpr int count = gpuntt::ThreadEntries::count;

        const int extended = tables.q_size + tables.bsk_size;
        const int m = blockIdx.z;
        const Modulus64 q = tables.q_bsk_modulus[m];
        const gpuntt::ThreadEntries entries = Forward().entries();

        Data64 values[4][count];
        for (int c = 0; c < 4; c++)
        {
            NTT::template load<Forward>(
                shared_memory,
                transformed + ((size_t(c) * extended + m) << LogN));
            Forward().execute(shared_memory,
                              tables.q_bsk_ntt_table + (size_t(m) << LogN), q);
#pragma unroll
            for (int e = 0; e < count; e++)
            {
                values[c][e] = shared_memory[entries.position[e]];
            }
        }

        for (int k = 0; k < 3; k++)
        {
#pragma unroll
            for (int e = 0; e < count; e++)
            {
                Data64 value;
                if (k == 0)
                {
                    value =
                        OPERATOR_GPU_64::mult(values[0][e], values[2][e], q);
                }
                else if (k == 1)
                {
                    value = OPERATOR_GPU_64::add(
                        OPERATOR_GPU_64::mult(values[0][e], values[3][e], q),
                        OPERATOR_GPU_64::mult(values[1][e], values[2][e], q),
                        q);
                }
                else
                {
                    value =
                        OPERATOR_GPU_64::mult(values[1][e], values[3][e], q);
                }
                shared_memory[entries.position[e]] = value;
            }
            __syncthreads();
            Inverse().execute(shared_memory,
                              tables.q_bsk_intt_table + (size_t(m) << LogN), q);
            NTT::template store<Inverse>(
                shared_memory, output + ((size_t(k) * extended + m) << LogN));
        }
    }

    // The tensor product, loaded into the first INTT stage of each of its
    // components (block z = k * M + m): d0 = a0 b0, d1 = a0 b1 + a1 b0,
    // d2 = a1 b1.
    template <int LogN>
    __global__ void
    bfv_multiplication_intt_first_kernel(const Data64* transformed,
                                         Data64* output,
                                         BFVMultiplicationTables tables)
    {
        using NTT = FusedNTT<LogN>;
        using Stage = typename NTT::InverseFirst;
        Data64* shared_memory = Stage::shared_memory();

        const int extended = tables.q_size + tables.bsk_size;
        const int k = blockIdx.z / extended;
        const int m = blockIdx.z % extended;
        const Modulus64 q = tables.q_bsk_modulus[m];
        const size_t stride = size_t(extended) << LogN;
        const Data64* a0 = transformed + (size_t(m) << LogN);
        const Data64* a1 = a0 + stride;
        const Data64* b0 = a0 + 2 * stride;
        const Data64* b1 = a0 + 3 * stride;

        const gpuntt::ThreadEntries entries = Stage().entries();
#pragma unroll
        for (int e = 0; e < gpuntt::ThreadEntries::count; e++)
        {
            const int j = NTT::coefficient(entries, e);
            Data64 value;
            if (k == 0)
            {
                value = OPERATOR_GPU_64::mult(a0[j], b0[j], q);
            }
            else if (k == 1)
            {
                value = OPERATOR_GPU_64::add(
                    OPERATOR_GPU_64::mult(a0[j], b1[j], q),
                    OPERATOR_GPU_64::mult(a1[j], b0[j], q), q);
            }
            else
            {
                value = OPERATOR_GPU_64::mult(a1[j], b1[j], q);
            }
            shared_memory[entries.position[e]] = value;
        }

        Stage().execute(shared_memory,
                        tables.q_bsk_intt_table + (size_t(m) << LogN), q);
        Stage().store(shared_memory, output);
    }

    // Last INTT stage of the product (block z = k * M + m), multiplied by t:
    // Q limbs also by (Q/q_m)^-1, as the start of the scaling by t/Q.
    template <int LogN>
    __global__ void
    bfv_multiplication_intt_last_kernel(const Data64* input, Data64* output,
                                        BFVMultiplicationTables tables)
    {
        using NTT = FusedNTT<LogN>;
        using Stage = typename NTT::InverseLast;
        Data64* shared_memory = Stage::shared_memory();

        const int q_size = tables.q_size;
        const int m = blockIdx.z % (q_size + tables.bsk_size);
        const Modulus64 q = tables.q_bsk_modulus[m];
        NTT::template load<Stage>(shared_memory,
                                  input + (size_t(blockIdx.z) << LogN));
        Stage().execute(shared_memory,
                        tables.q_bsk_intt_table + (size_t(m) << LogN), q);

        const Data64 n_inverse = tables.q_bsk_n_inverse[m];
        const Data64 t = tables.plain_modulus.value;
        Data64* poly = output + (size_t(blockIdx.z) << LogN);
        const gpuntt::ThreadEntries entries = Stage().entries();
#pragma unroll
        for (int e = 0; e < gpuntt::ThreadEntries::count; e++)
        {
            const Data64 x = OPERATOR_GPU_64::mult(
                shared_memory[entries.position[e]], n_inverse, q);
            Data64 value;
            if (m < q_size)
            {
                const Modulus64 qm = tables.q_modulus[m];
                value = OPERATOR_GPU_64::mult(x, t, qm);
                value = OPERATOR_GPU_64::mult(
                    value, tables.inv_punctured_prod_mod_q[m], qm);
            }
            else
            {
                value =
                    OPERATOR_GPU_64::mult(x, t, tables.bsk_modulus[m - q_size]);
            }
            poly[NTT::coefficient(entries, e)] = value;
        }
    }

    // Scaling by t/Q, step 1 (one thread per coefficient, group of Bsk limbs
    // in block y and component k in block z): the Bsk residues of the
    // quotient, times (B/b_i)^-1 for the B limbs; the m_sk limb is kept as it
    // is.
    __global__ void
    bfv_multiplication_floor_bsk_kernel(const Data64* scaled, Data64* quotient,
                                        BFVMultiplicationTables tables,
                                        int n_power)
    {
        __shared__ Data64 values[kConversionGroup * kMaxConversionInputs];
        __shared__ Data64 shoups[kConversionGroup * kMaxConversionInputs];

        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int first = blockIdx.y * kConversionGroup;
        const int k = blockIdx.z;
        const int q_size = tables.q_size;
        const int bsk_size = tables.bsk_size;
        load_shoup_rows(tables.base_change_matrix_bsk,
                        tables.base_change_matrix_bsk_shoup, first, bsk_size,
                        q_size, values, shoups);

        Data64 modulus[kConversionGroup];
#pragma unroll
        for (int g = 0; g < kConversionGroup; g++)
        {
            modulus[g] = (first + g < bsk_size)
                             ? tables.bsk_modulus[first + g].value
                             : 1;
        }
        const Data64* polys =
            scaled + ((size_t(k) * (q_size + bsk_size)) << n_power);
        Data64 sum[kConversionGroup];
        convert_group(polys, q_size, idx, n_power, values, shoups, modulus,
                      sum);

#pragma unroll
        for (int g = 0; g < kConversionGroup; g++)
        {
            const int i = first + g;
            if (i >= bsk_size)
            {
                break;
            }
            const Modulus64 b = tables.bsk_modulus[i];
            Data64 value = OPERATOR_GPU_64::sub(b.value, sum[g], b);
            value = OPERATOR_GPU_64::add(
                value, polys[(size_t(q_size + i) << n_power) + idx], b);
            value =
                OPERATOR_GPU_64::mult(value, tables.inv_prod_q_mod_bsk[i], b);
            if (i < bsk_size - 1)
            {
                value = OPERATOR_GPU_64::mult(
                    value, tables.inv_punctured_prod_mod_b[i], b);
            }
            quotient[((size_t(k) * bsk_size + i) << n_power) + idx] = value;
        }
    }

    // Scaling by t/Q, step 2 (one thread per coefficient, group of Q limbs
    // in block y and component k in block z): the quotient converted from B
    // to q_i and corrected by the Shenoy-Kumaresan term alpha_sk of the m_sk
    // limb.
    __global__ void
    bfv_multiplication_floor_q_kernel(const Data64* quotient, Data64* output,
                                      BFVMultiplicationTables tables,
                                      int n_power)
    {
        __shared__ Data64 values[kConversionGroup * kMaxConversionInputs];
        __shared__ Data64 shoups[kConversionGroup * kMaxConversionInputs];

        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int first = blockIdx.y * kConversionGroup;
        const int k = blockIdx.z;
        const int q_size = tables.q_size;
        const int b_size = tables.bsk_size - 1;
        load_shoup_rows(tables.base_change_matrix_q,
                        tables.base_change_matrix_q_shoup, first, q_size,
                        b_size, values, shoups);

        Data64 modulus[kConversionGroup];
#pragma unroll
        for (int g = 0; g < kConversionGroup; g++)
        {
            modulus[g] =
                (first + g < q_size) ? tables.q_modulus[first + g].value : 1;
        }
        Data64 sum[kConversionGroup];
        convert_group(quotient + ((size_t(k) * tables.bsk_size) << n_power),
                      b_size, idx, n_power, values, shoups, modulus, sum);

        const Modulus64 m_sk = tables.bsk_modulus[tables.bsk_size - 1];
        const Data64* polys =
            quotient + ((size_t(k) * tables.bsk_size) << n_power);
        Data64 alpha_sk = 0;
        for (int j = 0; j < b_size; j++)
        {
            alpha_sk = OPERATOR_GPU_64::add(
                alpha_sk,
                OPERATOR_GPU_64::mult(polys[(size_t(j) << n_power) + idx],
                                      tables.base_change_matrix_m_sk[j], m_sk),
                m_sk);
        }
        alpha_sk = OPERATOR_GPU_64::add(
            OPERATOR_GPU_64::sub(
                m_sk.value, polys[(size_t(b_size) << n_power) + idx], m_sk),
            alpha_sk, m_sk);
        alpha_sk =
            OPERATOR_GPU_64::mult(alpha_sk, tables.inv_prod_b_mod_m_sk, m_sk);
#pragma unroll
        for (int g = 0; g < kConversionGroup; g++)
        {
            const int i = first + g;
            if (i >= q_size)
            {
                break;
            }
            const Modulus64 q = tables.q_modulus[i];
            const Data64 m_sk_q = OPERATOR_GPU_64::reduce_forced(m_sk.value, q);
            const Data64 alpha_q = OPERATOR_GPU_64::reduce_forced(alpha_sk, q);
            Data64 inner;
            if (alpha_sk > (m_sk.value >> 1))
            {
                inner = OPERATOR_GPU_64::sub(m_sk_q, alpha_q, q);
                inner = OPERATOR_GPU_64::mult(inner, tables.prod_b_mod_q[i], q);
            }
            else
            {
                inner =
                    OPERATOR_GPU_64::sub(q.value, tables.prod_b_mod_q[i], q);
                inner = OPERATOR_GPU_64::mult(inner, alpha_q, q);
            }
            output[((size_t(k) * q_size + i) << n_power) + idx] =
                OPERATOR_GPU_64::add(sum[g], inner, q);
        }
    }

    // First NTT stage of polynomial z of input to output (block z, modulus
    // z).
    template <int LogN>
    __global__ void ntt_first_kernel(const Data64* input, Data64* output,
                                     const Data64* ntt_table,
                                     Modulus64* modulus)
    {
        using NTT = FusedNTT<LogN>;
        using Stage = typename NTT::ForwardFirst;
        Data64* shared_memory = Stage::shared_memory();

        const int r = blockIdx.z;
        const Modulus64 q = modulus[r];
        Stage().load(shared_memory, input, q);
        Stage().execute(shared_memory, ntt_table + (size_t(r) << LogN), q);
        Stage().store(shared_memory, output);
    }

    // Last NTT stage of polynomial z of data in place (block z, modulus z).
    template <int LogN>
    __global__ void ntt_last_kernel(Data64* transformed,
                                    const Data64* ntt_table, Modulus64* modulus)
    {
        using NTT = FusedNTT<LogN>;
        using Stage = typename NTT::ForwardLast;
        Data64* shared_memory = Stage::shared_memory();

        const int limb = blockIdx.z;
        const Modulus64 q = modulus[limb];
        Stage().load(shared_memory, transformed, q);
        Stage().execute(shared_memory, ntt_table + (size_t(limb) << LogN), q);
        Stage().store(shared_memory, transformed);
    }

    // First INTT stage of the c2 of the product of in1 and in2 (count limbs
    // per component, NTT domain), [a1 * b1]_q for limb z.
    template <int LogN>
    __global__ void
    multiply_c2_intt_first_kernel(const Data64* in1, const Data64* in2,
                                  Data64* output, const Data64* intt_table,
                                  Modulus64* modulus, int count)
    {
        using NTT = FusedNTT<LogN>;
        using Stage = typename NTT::InverseFirst;
        Data64* shared_memory = Stage::shared_memory();

        const int limb = blockIdx.z;
        const Modulus64 q = modulus[limb];
        const size_t offset = size_t(count + limb) << LogN;
        const gpuntt::ThreadEntries entries = Stage().entries();
#pragma unroll
        for (int e = 0; e < gpuntt::ThreadEntries::count; e++)
        {
            const int j = NTT::coefficient(entries, e);
            shared_memory[entries.position[e]] =
                OPERATOR_GPU_64::mult(in1[offset + j], in2[offset + j], q);
        }
        Stage().execute(shared_memory, intt_table + (size_t(limb) << LogN), q);
        Stage().store(shared_memory, output);
    }

    // Last INTT stage of polynomial z of data in place (block z, modulus z).
    template <int LogN>
    __global__ void
    intt_last_kernel(Data64* transformed, const Data64* intt_table,
                     Modulus64* modulus, const Data64* n_inverse)
    {
        using NTT = FusedNTT<LogN>;
        using Stage = typename NTT::InverseLast;
        Data64* shared_memory = Stage::shared_memory();

        const int limb = blockIdx.z;
        const Modulus64 q = modulus[limb];
        Stage().load(shared_memory, transformed, q);
        Stage().execute(shared_memory, intt_table + (size_t(limb) << LogN), q);

        Data64* poly = transformed + (size_t(limb) << LogN);
        const gpuntt::ThreadEntries entries = Stage().entries();
#pragma unroll
        for (int e = 0; e < gpuntt::ThreadEntries::count; e++)
        {
            poly[NTT::coefficient(entries, e)] = OPERATOR_GPU_64::mult(
                shared_memory[entries.position[e]], n_inverse[limb], q);
        }
    }

    // [round(value)]_q, with |round(value)| < 2^128 read from the bits of the
    // double.
    __device__ __forceinline__ Data64 encode_rns_value(double value,
                                                       Modulus64 q)
    {
        const double rounded = round(value);
        const bool negative = signbit(rounded);
        const Data64 bits = __double_as_longlong(fabs(rounded));
        const int exponent = int(bits >> 52);
        Data64 coeff[2] = {0, 0};
        if (exponent != 0)
        {
            const Data64 mantissa = (bits & ((1ULL << 52) - 1)) | (1ULL << 52);
            const int shift = exponent - 1075;
            if (shift < 0)
            {
                coeff[0] = mantissa >> -shift;
            }
            else if (shift < 64)
            {
                coeff[0] = mantissa << shift;
                coeff[1] = (shift == 0) ? 0 : mantissa >> (64 - shift);
            }
            else
            {
                coeff[1] = mantissa << (shift - 64);
            }
        }
        const Data64 reduced = OPERATOR_GPU_64::reduce(coeff, q);
        return negative ? OPERATOR_GPU_64::sub(q.value, reduced, q) : reduced;
    }

    // CKKS encoding of message (N/2 slots after the special IFFT, bit
    // reversed order) to limb z: coefficient j < N/2 is the real part of
    // slot j, coefficient j + N/2 the imaginary part, followed by the first
    // NTT stage.
    template <int LogN>
    __global__ void
    encode_ntt_first_kernel(const Complex64* message, Data64* output,
                            const Data64* ntt_table, Modulus64* modulus)
    {
        using NTT = FusedNTT<LogN>;
        using Stage = typename NTT::ForwardFirst;
        Data64* shared_memory = Stage::shared_memory();
        constexpr int half = NTT::n >> 1;

        const int r = blockIdx.z;
        const Modulus64 q = modulus[r];
        const gpuntt::ThreadEntries entries = Stage().entries();
#pragma unroll
        for (int e = 0; e < gpuntt::ThreadEntries::count; e++)
        {
            const int j = NTT::coefficient(entries, e);
            const int slot = __brev(j & (half - 1)) >> (33 - LogN);
            const Complex64 value = message[slot];
            shared_memory[entries.position[e]] =
                encode_rns_value((j < half) ? value.real() : value.imag(), q);
        }
        Stage().execute(shared_memory, ntt_table + (size_t(r) << LogN), q);
        NTT::template store<Stage>(shared_memory, output + (size_t(r) << LogN));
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

    // Last NTT stage of ct1 (skipped with InNTT), product with the secret
    // key and first INTT stage (blocks z < count); with InNTT, first INTT
    // stage of ct0 (blocks z >= count).
    template <int LogN, bool InNTT>
    __global__ void
    decryption_middle_kernel(const Data64* ct0, const Data64* ct1,
                             const Data64* secret_key, Data64* output,
                             const Data64* ntt_table, const Data64* intt_table,
                             Modulus64* modulus, int count)
    {
        using NTT = FusedNTT<LogN>;
        using Forward = typename NTT::ForwardLast;
        using Inverse = typename NTT::InverseFirst;
        Data64* shared_memory = Forward::shared_memory();

        const int z = blockIdx.z;
        const int limb = z % count;
        const Modulus64 q = modulus[limb];
        const size_t poly = size_t(limb) << LogN;
        const gpuntt::ThreadEntries entries = Forward().entries();

        if (z < count)
        {
            NTT::template load<Forward>(shared_memory, ct1 + poly);
            if constexpr (!InNTT)
            {
                Forward().execute(shared_memory, ntt_table + poly, q);
            }
#pragma unroll
            for (int e = 0; e < gpuntt::ThreadEntries::count; e++)
            {
                Data64& value = shared_memory[entries.position[e]];
                value = OPERATOR_GPU_64::mult(
                    value, secret_key[poly + NTT::coefficient(entries, e)], q);
            }
            if constexpr (!InNTT)
            {
                __syncthreads();
            }
        }
        else
        {
            NTT::template load<Inverse>(shared_memory, ct0 + poly);
        }
        Inverse().execute(shared_memory, intt_table + poly, q);
        NTT::template store<Inverse>(shared_memory,
                                     output + (size_t(z) << LogN));
    }

    // m = [t * (ct0 + ct1 * s) mod Q / Q] from the sums over the limbs of
    // [t * gamma * x_i * (Q/q_i)^-1]_{q_i} * (Q/q_i) mod t and mod gamma.
    __device__ __forceinline__ Data64 decryption_finish(
        Data64 sum_t, Data64 sum_gamma, Modulus64 plain_mod, Modulus64 gamma,
        Data64 mulq_inv_t, Data64 mulq_inv_gamma, Data64 inv_gamma)
    {
        sum_t = OPERATOR_GPU_64::mult(sum_t, mulq_inv_t, plain_mod);
        sum_gamma = OPERATOR_GPU_64::mult(sum_gamma, mulq_inv_gamma, gamma);

        Data64 result;
        if (sum_gamma > (gamma.value >> 1))
        {
            const Data64 gamma_t =
                OPERATOR_GPU_64::reduce_forced(gamma.value, plain_mod);
            const Data64 sum_gamma_t =
                OPERATOR_GPU_64::reduce_forced(sum_gamma, plain_mod);
            result = OPERATOR_GPU_64::sub(gamma_t, sum_gamma_t, plain_mod);
            result = OPERATOR_GPU_64::add(sum_t, result, plain_mod);
        }
        else
        {
            const Data64 sum_t_t =
                OPERATOR_GPU_64::reduce_forced(sum_t, plain_mod);
            const Data64 sum_gamma_t =
                OPERATOR_GPU_64::reduce_forced(sum_gamma, plain_mod);
            result = OPERATOR_GPU_64::sub(sum_t_t, sum_gamma_t, plain_mod);
        }
        return OPERATOR_GPU_64::mult(result, inv_gamma, plain_mod);
    }

    // Last INTT stage of ct1 * s for the limbs of group z (group_size limbs
    // from z * group_size), plus ct0, and the sums of decryption_finish over
    // them. One group writes the message; more groups write their sums to
    // partial (2 x groups polynomials).
    template <int LogN>
    __global__ void decryption_intt_last_kernel(
        const Data64* ct0, const Data64* product, Data64* partial,
        Data64* plain, const Data64* intt_table, Modulus64* modulus,
        const Data64* n_inverse, Modulus64 plain_mod, Modulus64 gamma,
        const Data64* Qi_t, const Data64* Qi_gamma, const Data64* Qi_inverse,
        Data64 mulq_inv_t, Data64 mulq_inv_gamma, Data64 inv_gamma, int count,
        int group_size)
    {
        using NTT = FusedNTT<LogN>;
        using Stage = typename NTT::InverseLast;
        Data64* shared_memory = Stage::shared_memory();

        const int first = blockIdx.z * group_size;
        const int last = min(first + group_size, count);
        const gpuntt::ThreadEntries entries = Stage().entries();
        Data64 sum_t[gpuntt::ThreadEntries::count] = {};
        Data64 sum_gamma[gpuntt::ThreadEntries::count] = {};

        for (int i = first; i < last; i++)
        {
            const Modulus64 q = modulus[i];
            const size_t poly = size_t(i) << LogN;
            NTT::template load<Stage>(shared_memory, product + poly);
            Stage().execute(shared_memory, intt_table + poly, q);

            const Data64 q_n_inverse = n_inverse[i];
            const Data64 gamma_q =
                OPERATOR_GPU_64::reduce_forced(gamma.value, q);
#pragma unroll
            for (int e = 0; e < gpuntt::ThreadEntries::count; e++)
            {
                const int j = NTT::coefficient(entries, e);
                Data64 mt = OPERATOR_GPU_64::mult(
                    shared_memory[entries.position[e]], q_n_inverse, q);
                mt = OPERATOR_GPU_64::add(ct0[poly + j], mt, q);
                mt = OPERATOR_GPU_64::mult(mt, plain_mod.value, q);
                mt = OPERATOR_GPU_64::mult(mt, gamma_q, q);
                mt = OPERATOR_GPU_64::mult(mt, Qi_inverse[i], q);

                Data64 mt_t = OPERATOR_GPU_64::reduce_forced(mt, plain_mod);
                Data64 mt_gamma = OPERATOR_GPU_64::reduce_forced(mt, gamma);
                mt_t = OPERATOR_GPU_64::mult(mt_t, Qi_t[i], plain_mod);
                mt_gamma = OPERATOR_GPU_64::mult(mt_gamma, Qi_gamma[i], gamma);
                sum_t[e] = OPERATOR_GPU_64::add(sum_t[e], mt_t, plain_mod);
                sum_gamma[e] =
                    OPERATOR_GPU_64::add(sum_gamma[e], mt_gamma, gamma);
            }
            __syncthreads();
        }

#pragma unroll
        for (int e = 0; e < gpuntt::ThreadEntries::count; e++)
        {
            const int j = NTT::coefficient(entries, e);
            if (gridDim.z == 1)
            {
                plain[j] =
                    decryption_finish(sum_t[e], sum_gamma[e], plain_mod, gamma,
                                      mulq_inv_t, mulq_inv_gamma, inv_gamma);
            }
            else
            {
                const size_t group = size_t(blockIdx.z) << LogN;
                partial[group + j] = sum_t[e];
                partial[(size_t(gridDim.z) << LogN) + group + j] = sum_gamma[e];
            }
        }
    }

    // Sums of the groups of decryption_intt_last_kernel and the message.
    __global__ void decryption_finish_kernel(const Data64* partial,
                                             Data64* plain, Modulus64 plain_mod,
                                             Modulus64 gamma, Data64 mulq_inv_t,
                                             Data64 mulq_inv_gamma,
                                             Data64 inv_gamma, int groups,
                                             int n_power)
    {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        Data64 sum_t = 0;
        Data64 sum_gamma = 0;
        for (int g = 0; g < groups; g++)
        {
            sum_t = OPERATOR_GPU_64::add(
                sum_t, partial[(size_t(g) << n_power) + idx], plain_mod);
            sum_gamma = OPERATOR_GPU_64::add(
                sum_gamma, partial[(size_t(groups + g) << n_power) + idx],
                gamma);
        }
        plain[idx] = decryption_finish(sum_t, sum_gamma, plain_mod, gamma,
                                       mulq_inv_t, mulq_inv_gamma, inv_gamma);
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

    // The constants of the ModDown steps for the prime q of one limb: per
    // step, half_mod and inverse with its Shoup constant, and floor(2^64 / q)
    // for reductions modulo q.
    struct DivideRoundConstants
    {
        Data64 half_mod[kMaxDroppedPrimes];
        Data64 inverse[kMaxDroppedPrimes];
        Data64 inverse_shoup[kMaxDroppedPrimes];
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
    // the divide kernel computes (input_i - t_i) * inverse_i instead.
    template <int LogN, bool OnePrime>
    __global__ void divide_round_lastq_ntt_convert_kernel(
        const Data64* rounded, const Data64* error, Data64* output,
        const Data64* ntt_table, Modulus64* modulus, const Data64* half_mod,
        const Data64* inverse, int dropped_count, int location_step, int count,
        int stride, bool limb_major)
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

    // First NTT stage of the plaintext lifted to the Q moduli (polynomials
    // z < Q) and of the ciphertext (Q <= z < 3Q); block z transforms
    // polynomial z + z_offset.
    template <int LogN>
    __global__ void cipherplain_multiplication_ntt_first_kernel(
        const Data64* cipher, const Data64* plain, Data64* output,
        const Data64* ntt_table, Modulus64* modulus,
        const Data64* plain_upper_half_increment,
        Data64 plain_upper_half_threshold, int decomp_size, int z_offset)
    {
        using NTT = FusedNTT<LogN>;
        using Stage = typename NTT::ForwardFirst;
        Data64* shared_memory = Stage::shared_memory();

        const int z = blockIdx.z + z_offset;
        const int limb = z % decomp_size;
        const Modulus64 q = modulus[limb];

        if (z < decomp_size)
        {
            const Data64 increment = plain_upper_half_increment[limb];
            const gpuntt::ThreadEntries entries = Stage().entries();
#pragma unroll
            for (int k = 0; k < gpuntt::ThreadEntries::count; k++)
            {
                const Data64 plain_reg = plain[NTT::coefficient(entries, k)];
                shared_memory[entries.position[k]] =
                    (plain_reg >= plain_upper_half_threshold)
                        ? OPERATOR_GPU_64::add(plain_reg, increment, q)
                        : plain_reg;
            }
        }
        else
        {
            NTT::template load<Stage>(
                shared_memory, cipher + (size_t(z - decomp_size) << LogN));
        }

        Stage().execute(shared_memory, ntt_table + (size_t(limb) << LogN), q);
        NTT::template store<Stage>(shared_memory, output + (size_t(z) << LogN));
    }

    // Last NTT stage of component c of limb i (block z = 2 * i + c, so that
    // both components read the plaintext limb from L2), its product with the
    // plaintext and the first INTT stage of the product.
    template <int LogN>
    __global__ void cipherplain_multiplication_ntt_middle_kernel(
        const Data64* transformed, Data64* output, const Data64* ntt_table,
        const Data64* intt_table, Modulus64* modulus, int decomp_size)
    {
        using NTT = FusedNTT<LogN>;
        using Forward = typename NTT::ForwardLast;
        using Inverse = typename NTT::InverseFirst;
        Data64* shared_memory = Forward::shared_memory();

        const int limb = blockIdx.z >> 1;
        const size_t poly = size_t(blockIdx.z & 1) * decomp_size + limb;
        const Modulus64 q = modulus[limb];
        const Data64* plain = transformed + (size_t(limb) << LogN);

        NTT::template load<Forward>(shared_memory,
                                    transformed +
                                        ((size_t(decomp_size) + poly) << LogN));
        Forward().execute(shared_memory, ntt_table + (size_t(limb) << LogN), q);
        const gpuntt::ThreadEntries entries = Forward().entries();
#pragma unroll
        for (int k = 0; k < gpuntt::ThreadEntries::count; k++)
        {
            Data64& value = shared_memory[entries.position[k]];
            value = OPERATOR_GPU_64::mult(
                value, plain[NTT::coefficient(entries, k)], q);
        }
        __syncthreads();
        Inverse().execute(shared_memory, intt_table + (size_t(limb) << LogN),
                          q);
        NTT::template store<Inverse>(shared_memory, output + (poly << LogN));
    }

    // Last INTT stage of the products.
    template <int LogN>
    __global__ void cipherplain_multiplication_ntt_last_kernel(
        Data64* output, const Data64* intt_table, Modulus64* modulus,
        const Data64* n_inverse, int decomp_size)
    {
        using NTT = FusedNTT<LogN>;
        using Stage = typename NTT::InverseLast;
        Data64* shared_memory = Stage::shared_memory();

        const int limb = blockIdx.z % decomp_size;
        const Modulus64 q = modulus[limb];
        Stage().load(shared_memory, output, q);
        Stage().execute(shared_memory, intt_table + (size_t(limb) << LogN), q);
        Stage().store(shared_memory, output, q, n_inverse[limb]);
    }

    void divide_round_lastq_ntt(
        const Data64* input, const Data64* error, const Data64* ct,
        const Data64* ct2, Data64* output, Data64* temp,
        const Data64* ntt_table, const Data64* intt_table, Modulus64* modulus,
        const Data64* n_inverse, const Data64* half, const Data64* half_mod,
        const Data64* inverse, int dropped_first, int dropped_count,
        int location_step, int count, int stride, int ct_components,
        int galois_elt_inverse, int n_power, cudaStream_t stream)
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
                        location_step, count, stride, ct2 != nullptr);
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

    void multiply_c2_intt(const Data64* in1, const Data64* in2, Data64* output,
                          const Data64* intt_table, Modulus64* modulus,
                          const Data64* n_inverse, int count, int n_power,
                          cudaStream_t stream)
    {
        dispatch_ring_size(n_power,
                           [&](auto log_n)
                           {
                               constexpr int LogN = decltype(log_n)::value;
                               using NTT = FusedNTT<LogN>;
                               launch_stage<typename NTT::InverseFirst>(
                                   multiply_c2_intt_first_kernel<LogN>, count,
                                   stream, in1, in2, output, intt_table,
                                   modulus, count);
                               HEONGPU_CUDA_CHECK(cudaGetLastError());

                               launch_stage<typename NTT::InverseLast>(
                                   intt_last_kernel<LogN>, count, stream,
                                   output, intt_table, modulus, n_inverse);
                               HEONGPU_CUDA_CHECK(cudaGetLastError());
                           });
    }

    void cipherplain_multiplication_ntt(
        const Data64* cipher, const Data64* plain, Data64* output, Data64* temp,
        const Data64* ntt_table, const Data64* intt_table, Modulus64* modulus,
        const Data64* n_inverse, const Data64* plain_upper_half_increment,
        Data64 plain_upper_half_threshold, int decomp_size, int n_power,
        cudaStream_t stream)
    {
        dispatch_ring_size(
            n_power,
            [&](auto log_n)
            {
                constexpr int LogN = decltype(log_n)::value;
                using NTT = FusedNTT<LogN>;

                // When the transformed polynomials do not fit in half of the
                // L2 cache, the plaintext is transformed first, so that it
                // stays in L2 between its two stages.
                const size_t bytes =
                    (size_t(3 * decomp_size) << LogN) * sizeof(Data64);
                const bool split = 2 * bytes > l2_cache_size();
                launch_stage<typename NTT::ForwardFirst>(
                    cipherplain_multiplication_ntt_first_kernel<LogN>,
                    split ? decomp_size : 3 * decomp_size, stream, cipher,
                    plain, temp, ntt_table, modulus, plain_upper_half_increment,
                    plain_upper_half_threshold, decomp_size, 0);
                HEONGPU_CUDA_CHECK(cudaGetLastError());

                launch_stage<typename NTT::ForwardLast>(
                    ntt_last_kernel<LogN>, decomp_size, stream, temp, ntt_table,
                    modulus);
                HEONGPU_CUDA_CHECK(cudaGetLastError());

                if (split)
                {
                    launch_stage<typename NTT::ForwardFirst>(
                        cipherplain_multiplication_ntt_first_kernel<LogN>,
                        2 * decomp_size, stream, cipher, plain, temp, ntt_table,
                        modulus, plain_upper_half_increment,
                        plain_upper_half_threshold, decomp_size, decomp_size);
                    HEONGPU_CUDA_CHECK(cudaGetLastError());
                }

                launch_stage<typename NTT::ForwardLast>(
                    cipherplain_multiplication_ntt_middle_kernel<LogN>,
                    2 * decomp_size, stream, temp, output, ntt_table,
                    intt_table, modulus, decomp_size);
                HEONGPU_CUDA_CHECK(cudaGetLastError());

                launch_stage<typename NTT::InverseLast>(
                    cipherplain_multiplication_ntt_last_kernel<LogN>,
                    2 * decomp_size, stream, output, intt_table, modulus,
                    n_inverse, decomp_size);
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

    void bfv_multiplication_ntt(const Data64* in1, const Data64* in2,
                                Data64* output, Data64* temp,
                                const BFVMultiplicationTables& tables,
                                int n_power, cudaStream_t stream)
    {
        dispatch_ring_size(
            n_power,
            [&](auto log_n)
            {
                constexpr int LogN = decltype(log_n)::value;
                using NTT = FusedNTT<LogN>;
                const int q_size = tables.q_size;
                const int bsk_size = tables.bsk_size;
                const int extended = q_size + bsk_size;

                // temp: the extended inputs (4 x extended limbs), then 3 x
                // extended limbs that hold the product after the first INTT
                // stage and then the quotient.
                Data64* transformed = temp;
                Data64* work = temp + (size_t(4 * extended) << LogN);
                const int bsk_groups =
                    (bsk_size + kConversionGroup - 1) / kConversionGroup;
                bfv_multiplication_extend_kernel<<<
                    dim3(NTT::n >> 8, bsk_groups, 4), 256, 0, stream>>>(
                    in1, in2, transformed, tables, LogN);
                HEONGPU_CUDA_CHECK(cudaGetLastError());

                launch_stage<typename NTT::ForwardFirst>(
                    bfv_multiplication_ntt_first_kernel<LogN>, 4 * extended,
                    stream, in1, in2, transformed, tables);
                HEONGPU_CUDA_CHECK(cudaGetLastError());

                // One kernel per limb ends the NTT of the four inputs and
                // starts the INTT of the product when there are enough limbs
                // to fill the GPU; otherwise both stages run on all
                // polynomials.
                const dim3 grid = NTT::ForwardLast::grid(extended);
                if (size_t(grid.x) * grid.y * grid.z >=
                    4 * size_t(multiprocessor_count()))
                {
                    launch_stage<typename NTT::ForwardLast>(
                        bfv_multiplication_middle_kernel<LogN>, extended,
                        stream, transformed, work, tables);
                }
                else
                {
                    launch_stage<typename NTT::ForwardLast>(
                        bfv_multiplication_ntt_last_kernel<LogN>, 4 * extended,
                        stream, transformed, tables);
                    HEONGPU_CUDA_CHECK(cudaGetLastError());
                    launch_stage<typename NTT::InverseFirst>(
                        bfv_multiplication_intt_first_kernel<LogN>,
                        3 * extended, stream, transformed, work, tables);
                }
                HEONGPU_CUDA_CHECK(cudaGetLastError());

                // The scaled product replaces the extended inputs.
                Data64* scaled = transformed;
                launch_stage<typename NTT::InverseLast>(
                    bfv_multiplication_intt_last_kernel<LogN>, 3 * extended,
                    stream, work, scaled, tables);
                HEONGPU_CUDA_CHECK(cudaGetLastError());

                Data64* quotient = work;
                bfv_multiplication_floor_bsk_kernel<<<
                    dim3(NTT::n >> 8, bsk_groups, 3), 256, 0, stream>>>(
                    scaled, quotient, tables, LogN);
                HEONGPU_CUDA_CHECK(cudaGetLastError());

                bfv_multiplication_floor_q_kernel<<<
                    dim3(NTT::n >> 8,
                         (q_size + kConversionGroup - 1) / kConversionGroup, 3),
                    256, 0, stream>>>(quotient, output, tables, LogN);
                HEONGPU_CUDA_CHECK(cudaGetLastError());
            });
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

    void decryption_intt(const Data64* ct0, const Data64* ct1,
                         const Data64* secret_key, Data64* plain, Data64* temp,
                         const Data64* ntt_table, const Data64* intt_table,
                         Modulus64* modulus, const Data64* n_inverse,
                         Modulus64 plain_mod, Modulus64 gamma,
                         const Data64* Qi_t, const Data64* Qi_gamma,
                         const Data64* Qi_inverse, Data64 mulq_inv_t,
                         Data64 mulq_inv_gamma, Data64 inv_gamma, int count,
                         bool in_ntt_domain, int n_power, cudaStream_t stream)
    {
        dispatch_ring_size(
            n_power,
            [&](auto log_n)
            {
                constexpr int LogN = decltype(log_n)::value;
                using NTT = FusedNTT<LogN>;
                using Last = typename NTT::InverseLast;
                Data64* product = temp;
                const Data64* ct0_coeff = ct0;

                if (in_ntt_domain)
                {
                    launch_stage<typename NTT::ForwardLast>(
                        decryption_middle_kernel<LogN, true>, 2 * count, stream,
                        ct0, ct1, secret_key, product, ntt_table, intt_table,
                        modulus, count);
                    HEONGPU_CUDA_CHECK(cudaGetLastError());

                    launch_stage<Last>(
                        cipherplain_multiplication_ntt_last_kernel<LogN>, count,
                        stream, product + (size_t(count) << LogN), intt_table,
                        modulus, n_inverse, count);
                    HEONGPU_CUDA_CHECK(cudaGetLastError());
                    ct0_coeff = product + (size_t(count) << LogN);
                }
                else
                {
                    launch_stage<typename NTT::ForwardFirst>(
                        ntt_first_kernel<LogN>, count, stream, ct1, product,
                        ntt_table, modulus);
                    HEONGPU_CUDA_CHECK(cudaGetLastError());

                    launch_stage<typename NTT::ForwardLast>(
                        decryption_middle_kernel<LogN, false>, count, stream,
                        ct0, product, secret_key, product, ntt_table,
                        intt_table, modulus, count);
                    HEONGPU_CUDA_CHECK(cudaGetLastError());
                }

                // Enough limb groups to fill the GPU.
                const int blocks = Last::grid(1).x * Last::grid(1).y;
                const int wanted =
                    (4 * multiprocessor_count() + blocks - 1) / blocks;
                const int groups_max = std::max(1, std::min(count, wanted));
                const int group_size = (count + groups_max - 1) / groups_max;
                const int groups = (count + group_size - 1) / group_size;
                Data64* partial = temp + (size_t(2 * count) << LogN);

                launch_stage<Last>(
                    decryption_intt_last_kernel<LogN>, groups, stream,
                    ct0_coeff, product, partial, plain, intt_table, modulus,
                    n_inverse, plain_mod, gamma, Qi_t, Qi_gamma, Qi_inverse,
                    mulq_inv_t, mulq_inv_gamma, inv_gamma, count, group_size);
                HEONGPU_CUDA_CHECK(cudaGetLastError());

                if (groups > 1)
                {
                    decryption_finish_kernel<<<(NTT::n >> 8), 256, 0, stream>>>(
                        partial, plain, plain_mod, gamma, mulq_inv_t,
                        mulq_inv_gamma, inv_gamma, groups, LogN);
                    HEONGPU_CUDA_CHECK(cudaGetLastError());
                }
            });
    }

    void encode_ckks_ntt(const Complex64* message, Data64* output,
                         const Data64* ntt_table, Modulus64* modulus, int count,
                         int n_power, cudaStream_t stream)
    {
        dispatch_ring_size(n_power,
                           [&](auto log_n)
                           {
                               constexpr int LogN = decltype(log_n)::value;
                               using NTT = FusedNTT<LogN>;
                               launch_stage<typename NTT::ForwardFirst>(
                                   encode_ntt_first_kernel<LogN>, count, stream,
                                   message, output, ntt_table, modulus);
                               HEONGPU_CUDA_CHECK(cudaGetLastError());

                               launch_stage<typename NTT::ForwardLast>(
                                   ntt_last_kernel<LogN>, count, stream, output,
                                   ntt_table, modulus);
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
