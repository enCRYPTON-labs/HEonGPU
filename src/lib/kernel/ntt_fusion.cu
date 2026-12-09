// Copyright 2026 Alişah Özcan
// Copyright 2026 enCRYPTON-Labs
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#include <heongpu/kernel/ntt_fusion.cuh>
#include <heongpu/kernel/switchkey.cuh>
#include <heongpu/kernel/multiplication.cuh>
#include <heongpu/util/devicevector.cuh>
#include <heongpu/util/util.cuh>

namespace heongpu
{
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

    // ModUp of c1 (coefficient form, count limbs) to the extended basis and
    // the first NTT stage of each digit limb (block z = j * extended + r for
    // limb r of digit j). OnePrime: every digit is one prime, lifted to its
    // centered representative. Otherwise c1 holds the partial products and
    // overflow the estimates of decompose_partials_kernel, and limb r is
    // sum_i partial_i * matrix_ri - overflow * prod_r; with ReducePartials
    // (CKKS) the partials are first reduced modulo the prime of limb r.
    template <int LogN, bool OnePrime, bool ReducePartials>
    __global__ void decompose_ntt_first_kernel(
        const Data64* c1, const Data64* overflow, Data64* digits,
        const Data64* ntt_table, Modulus64* modulus,
        const Data64* base_change_matrix, const Data64* prod, const int* I_j_,
        const int* I_location_, int count, int extended, int depth)
    {
        using NTT = FusedNTT<LogN>;
        using Stage = typename NTT::ForwardFirst;
        Data64* shared_memory = Stage::shared_memory();

        const int digit = blockIdx.z / extended;
        const int r = blockIdx.z % extended;
        const int prime = extended_prime(r, count, depth);
        const Modulus64 q = modulus[prime];

        const gpuntt::ThreadEntries entries = Stage().entries();
#pragma unroll
        for (int e = 0; e < gpuntt::ThreadEntries::count; e++)
        {
            const int j = NTT::coefficient(entries, e);
            Data64 result;
            if constexpr (OnePrime)
            {
                const Data64 value = c1[(size_t(digit) << LogN) + j];
                const Data64 p = modulus[digit].value;
                // The centered representative is value - p when
                // value > p / 2; its residues are those of -(p - value).
                const bool negative = value > (p >> 1);
                const Data64 magnitude = negative ? (p - value) : value;
                result = OPERATOR_GPU_64::reduce_forced(magnitude, q);
                if (negative && result != 0)
                {
                    result = q.value - result;
                }
            }
            else
            {
                const int I_j = I_j_[digit];
                const int I_location = I_location_[digit];
                const Data64* matrix =
                    base_change_matrix + (r * I_j) + (I_location * extended);
                Data64 sum = 0;
                for (int i = 0; i < I_j; i++)
                {
                    Data64 term = c1[(size_t(I_location + i) << LogN) + j];
                    if constexpr (ReducePartials)
                    {
                        term = OPERATOR_GPU_64::reduce_forced(term, q);
                    }
                    term = OPERATOR_GPU_64::mult(term, matrix[i], q);
                    sum = OPERATOR_GPU_64::add(sum, term, q);
                }
                const Data64 r_mul =
                    OPERATOR_GPU_64::mult(overflow[(size_t(digit) << LogN) + j],
                                          prod[r + (digit * extended)], q);
                result = OPERATOR_GPU_64::sub(sum, r_mul, q);
            }
            shared_memory[entries.position[e]] = result;
        }

        Stage().execute(shared_memory, ntt_table + (size_t(prime) << LogN), q);
        Stage().store(shared_memory, digits);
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

    // Last NTT stage of the digits and their products with the key, summed
    // over the digits: limb r of component c of output is
    // sum_j NTT(digit_j)_r * key[j][c][r] (block z = r). With DigitsComplete
    // the digits are already in the NTT domain; with InverseFirst the sums
    // leave after the first INTT stage.
    template <int LogN, bool DigitsComplete, bool InverseFirst>
    __global__ void keyswitch_multiply_accumulate_ntt_kernel(
        const Data64* digits, const Data64* __restrict__ key, Data64* output,
        const Data64* ntt_table, const Data64* intt_table, Modulus64* modulus,
        int count, int extended, int depth, int digit_count, int key_extended)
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
    // dropped_first + dropped_count - 1 - s, as
    // divide_round_lastq_extended_leveled_kernel does. Limb k of component c
    // of dropped is replaced by the rounded value of step
    // dropped_count - 1 - k (one thread per coefficient and component).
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

    // The rounding term of limb i of component c (block z = c * count + i):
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
        int stride)
    {
        using NTT = FusedNTT<LogN>;
        using Stage = typename NTT::ForwardFirst;
        Data64* shared_memory = Stage::shared_memory();

        const int component = blockIdx.z / count;
        const int limb = blockIdx.z % count;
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
                value = 0;
                int location = 0;
                for (int step = 0; step < dropped_count; step++)
                {
                    const int top = dropped_count - 1 - step;
                    Data64 x = OPERATOR_GPU_64::reduce_forced(
                        polys[(size_t(top) << LogN) + j], q);
                    x = OPERATOR_GPU_64::sub(x, half_mod[location + limb], q);
                    x = OPERATOR_GPU_64::sub(value, x, q);
                    value =
                        OPERATOR_GPU_64::mult(x, inverse[location + limb], q);
                    location += location_step - 1 - step;
                }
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
    // output_i = input_i * V_i + term_i (+ ct_i), with V_i the product of the
    // inverses of the dropped primes modulo q_i. With Permute the result is
    // permuted by the automorphism whose inverse is galois_elt_inverse.
    template <int LogN, bool OnePrime, bool Permute>
    __global__ void divide_round_lastq_ntt_divide_kernel(
        Data64* converted, const Data64* input, const Data64* ct,
        Data64* output, const Data64* ntt_table, Modulus64* modulus,
        const Data64* inverse, int dropped_count, int location_step, int count,
        int stride, int ct_components, int galois_elt_inverse)
    {
        using NTT = FusedNTT<LogN>;
        using Stage = typename NTT::ForwardLast;
        Data64* shared_memory = Stage::shared_memory();

        const int component = blockIdx.z / count;
        const int limb = blockIdx.z % count;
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
        const Data64* ct_poly =
            add_ct ? ct + ((size_t(component) * count + limb) << LogN)
                   : nullptr;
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
                value = OPERATOR_GPU_64::add(ct_poly[j], value, q);
            }

            int destination = j;
            if constexpr (Permute)
            {
                // Slot j holds the evaluation at the root of exponent
                // 2 * bitrev(j) + 1; the automorphism moves it to the slot
                // of exponent galois_elt_inverse times it.
                constexpr int shift = 32 - LogN;
                const int exponent = 2 * int(__brev(j) >> shift) + 1;
                const int moved = int(
                    (static_cast<long long>(galois_elt_inverse) * exponent) %
                    (2 * NTT::n));
                destination = int(__brev((moved - 1) >> 1) >> shift);
            }
            output_poly[destination] = value;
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
    // steps of divide_round_lastq_extended_leveled_kernel (error, if given,
    // added before), plus limb i of ct for the first ct_components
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

    void divide_round_lastq_ntt(const Data64* input, const Data64* error,
                                const Data64* ct, Data64* output, Data64* temp,
                                const Data64* ntt_table,
                                const Data64* intt_table, Modulus64* modulus,
                                const Data64* n_inverse, const Data64* half,
                                const Data64* half_mod, const Data64* inverse,
                                int dropped_first, int dropped_count,
                                int location_step, int count, int stride,
                                int ct_components, int galois_elt_inverse,
                                int n_power, cudaStream_t stream)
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
                        location_step, count, stride);
                    HEONGPU_CUDA_CHECK(cudaGetLastError());

                    if (galois_elt_inverse != 0)
                    {
                        launch_stage<typename NTT::ForwardLast>(
                            divide_round_lastq_ntt_divide_kernel<LogN, OnePrime,
                                                                 true>,
                            2 * count, stream, converted, input, ct, output,
                            ntt_table, modulus, inverse, dropped_count,
                            location_step, count, stride, ct_components,
                            galois_elt_inverse);
                    }
                    else
                    {
                        launch_stage<typename NTT::ForwardLast>(
                            divide_round_lastq_ntt_divide_kernel<LogN, OnePrime,
                                                                 false>,
                            2 * count, stream, converted, input, ct, output,
                            ntt_table, modulus, inverse, dropped_count,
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

    void decompose_ntt(const Data64* c1, Data64* digits,
                       const Data64* ntt_table, Modulus64* modulus,
                       const Data64* base_change_matrix, const Data64* Mi_inv,
                       const Data64* prod, const int* I_j,
                       const int* I_location, int digit_count, int count,
                       int extended, int depth, bool one_prime,
                       bool reduce_partials, bool last_stage, int n_power,
                       cudaStream_t stream)
    {
        dispatch_ring_size(
            n_power,
            [&](auto log_n)
            {
                constexpr int LogN = decltype(log_n)::value;
                using NTT = FusedNTT<LogN>;
                const int batch = digit_count * extended;
                if (one_prime)
                {
                    launch_stage<typename NTT::ForwardFirst>(
                        decompose_ntt_first_kernel<LogN, true, true>, batch,
                        stream, c1, nullptr, digits, ntt_table, modulus,
                        base_change_matrix, prod, I_j, I_location, count,
                        extended, depth);
                }
                else
                {
                    DeviceVector<Data64> partials(
                        (size_t(count + digit_count) << LogN), stream);
                    Data64* overflow =
                        partials.data() + (size_t(count) << LogN);
                    decompose_partials_kernel<<<dim3(NTT::n >> 8, digit_count),
                                                256, 0, stream>>>(
                        c1, partials.data(), overflow, modulus, Mi_inv, I_j,
                        I_location, LogN);
                    HEONGPU_CUDA_CHECK(cudaGetLastError());
                    auto convert = [&](auto reduce)
                    {
                        launch_stage<typename NTT::ForwardFirst>(
                            decompose_ntt_first_kernel<LogN, false,
                                                       decltype(reduce)::value>,
                            batch, stream, partials.data(), overflow, digits,
                            ntt_table, modulus, base_change_matrix, prod, I_j,
                            I_location, count, extended, depth);
                    };
                    if (reduce_partials)
                    {
                        convert(std::true_type());
                    }
                    else
                    {
                        convert(std::false_type());
                    }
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
                            decltype(inverse)::value>,
                        extended, stream, digits, key, output, ntt_table,
                        intt_table, modulus, count, extended, depth,
                        digit_count, key_extended);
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
                                 int location_step, int count,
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
                    2 * dropped_count, stream, input, error, temp, intt_table,
                    modulus, n_inverse, half, dropped_first, dropped_count,
                    count);
                HEONGPU_CUDA_CHECK(cudaGetLastError());

                if (dropped_count > 1)
                {
                    divide_round_lastq_ntt_round_kernel<<<dim3(NTT::n >> 8, 2),
                                                          256, 0, stream>>>(
                        temp, modulus, half, half_mod, inverse, dropped_first,
                        dropped_count, location_step, LogN);
                    HEONGPU_CUDA_CHECK(cudaGetLastError());
                }

                if (galois_elt != 0)
                {
                    launch_stage<typename NTT::InverseLast>(
                        divide_round_lastq_intt_kernel<LogN, true>, 2 * count,
                        stream, input, error, temp, ct, output, intt_table,
                        modulus, n_inverse, half_mod, inverse, plain,
                        dropped_count, location_step, count, ct_components,
                        galois_elt);
                }
                else
                {
                    launch_stage<typename NTT::InverseLast>(
                        divide_round_lastq_intt_kernel<LogN, false>, 2 * count,
                        stream, input, error, temp, ct, output, intt_table,
                        modulus, n_inverse, half_mod, inverse, plain,
                        dropped_count, location_step, count, ct_components, 0);
                }
                HEONGPU_CUDA_CHECK(cudaGetLastError());
            });
    }

} // namespace heongpu
