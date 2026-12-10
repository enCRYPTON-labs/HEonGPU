// Copyright 2024-2026 Alişah Özcan
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#include <heongpu/kernel/encoding.cuh>
#include <heongpu/kernel/ntt.cuh>
#include <heongpu/util/util.cuh>

namespace heongpu
{

    __global__ void encode_kernel_bfv(Data64* message_encoded, Data64* message,
                                      Data64* location_info,
                                      Modulus64* plain_mod, int message_size)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;

        int location = location_info[idx];

        if (idx < message_size)
        {
            int64_t message_in = static_cast<int64_t>(message[idx]);
            message_in =
                (message_in < 0) ? message_in + plain_mod[0].value : message_in;

            message_encoded[location] = static_cast<Data64>(message_in);
        }
        else
        {
            Data64 zero = 0;
            message_encoded[location] = zero;
        }
    }

    __global__ void decode_kernel_bfv(Data64* message, Data64* message_encoded,
                                      Data64* location_info)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;

        int location = location_info[idx];
        message[idx] = message_encoded[location];
    }

    __global__ void encode_kernel_double_ckks_conversion(
        Data64* plaintext, double message, Modulus64* modulus,
        int coeff_modulus_count, double two_pow_64, int n_power)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x; // ring_size

        double message_r = message;

        double coeff_double = round(message_r);
        bool is_negative = signbit(coeff_double);
        coeff_double = fabs(coeff_double);

        // Change Type
        Data64 coeff[2] = {
            static_cast<std::uint64_t>(fmod(coeff_double, two_pow_64)),
            static_cast<std::uint64_t>(coeff_double / two_pow_64)};

        if (is_negative)
        {
            for (int i = 0; i < coeff_modulus_count; i++)
            {
                Data64 temp = OPERATOR_GPU_64::reduce(coeff, modulus[i]);
                plaintext[idx + (i << n_power)] =
                    OPERATOR_GPU_64::sub(modulus[i].value, temp, modulus[i]);
            }
        }
        else
        {
            for (int i = 0; i < coeff_modulus_count; i++)
            {
                plaintext[idx + (i << n_power)] =
                    OPERATOR_GPU_64::reduce(coeff, modulus[i]);
            }
        }
    }

    __global__ void encode_kernel_coeff_ckks_conversion(
        Data64* plaintext, double* message, Modulus64* modulus,
        int coeff_modulus_count, double two_pow_64, double scale, int n_power)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x; // ring_size

        double coeff_double = round(message[idx] * scale);
        bool is_negative = signbit(coeff_double);
        coeff_double = fabs(coeff_double);

        Data64 coeff[2] = {
            static_cast<std::uint64_t>(fmod(coeff_double, two_pow_64)),
            static_cast<std::uint64_t>(coeff_double / two_pow_64)};

        if (is_negative)
        {
            for (int i = 0; i < coeff_modulus_count; i++)
            {
                Data64 temp = OPERATOR_GPU_64::reduce(coeff, modulus[i]);
                plaintext[idx + (i << n_power)] =
                    OPERATOR_GPU_64::sub(modulus[i].value, temp, modulus[i]);
            }
        }
        else
        {
            for (int i = 0; i < coeff_modulus_count; i++)
            {
                plaintext[idx + (i << n_power)] =
                    OPERATOR_GPU_64::reduce(coeff, modulus[i]);
            }
        }
    }

    //////////////////////////////
    //////////////////////////////
    //////////////////////////////

    __global__ void fill_complex_kernel(Complex64* output, Complex64 value)
    {
        output[blockIdx.x * blockDim.x + threadIdx.x] = value;
    }

    __global__ void double_to_complex_kernel(double* input, Complex64* output)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;

        double in = input[idx];

        Complex64 c_in(in, 0.0);
        output[idx] = c_in;
    }

    __global__ void complex_to_double_kernel(Complex64* input, double* output)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;

        Complex64 in = input[idx];

        double d_in = in.real();
        output[idx] = d_in;
    }

    //

    // The CRT composition of one coefficient of plaintext (count limbs),
    // centered and divided by scale. The big integer lives at
    // compose[k * stride] (dynamic shared memory).
    __device__ __forceinline__ double
    compose_coefficient(const Data64* plaintext, int coefficient,
                        Modulus64* modulus, const Data64* Mi_inv,
                        const Data64* Mi, const Data64* upper_half_threshold,
                        const Data64* decryption_modulus, int count,
                        double scale, double two_pow_64, int n_power,
                        Data64* compose, int stride)
    {
        for (int k = 0; k < count; k++)
        {
            compose[k * stride] = 0;
        }

        for (int i = 0; i < count; i++)
        {
            Data64 base = plaintext[coefficient + (i << n_power)];
            Data64 temp = OPERATOR_GPU_64::mult(base, Mi_inv[i], modulus[i]);

            // compose = (compose + Mi_i * temp) mod 2^(64 * count)
            const Data64* row = Mi + (i * count);
            Data64 carry = 0;
            for (int k = 0; k < count; k++)
            {
                const Data64 low = row[k] * temp;
                Data64 sum = compose[k * stride] + low;
                Data64 next = (sum < low);
                sum += carry;
                next += (sum < carry);
                compose[k * stride] = sum;
                carry = __umul64hi(row[k], temp) + next;
            }

            // compose >= Q: compose -= Q
            int k = count - 1;
            while (k >= 0 && compose[k * stride] == decryption_modulus[k])
            {
                k--;
            }
            if (k < 0 || compose[k * stride] > decryption_modulus[k])
            {
                Data64 borrow = 0;
                for (int j = 0; j < count; j++)
                {
                    const Data64 word = compose[j * stride];
                    const Data64 diff = word - decryption_modulus[j] - borrow;
                    borrow = (word < decryption_modulus[j]) ||
                             (word == decryption_modulus[j] && borrow);
                    compose[j * stride] = diff;
                }
            }
        }

        // compose >= upper_half_threshold: the value is negative.
        int k = count - 1;
        while (k >= 0 && compose[k * stride] == upper_half_threshold[k])
        {
            k--;
        }
        const bool negative =
            (k < 0 || compose[k * stride] > upper_half_threshold[k]);

        double result = double(0.0);
        double scaled_two_pow_64 = double(1.0) / scale;
        for (int j = 0; j < count; j++, scaled_two_pow_64 *= two_pow_64)
        {
            const Data64 word = compose[j * stride];
            if (negative)
            {
                if (word > decryption_modulus[j])
                {
                    auto diff = word - decryption_modulus[j];
                    result +=
                        diff ? static_cast<double>(diff) * scaled_two_pow_64
                             : 0.0;
                }
                else
                {
                    auto diff = decryption_modulus[j] - word;
                    result -=
                        diff ? static_cast<double>(diff) * scaled_two_pow_64
                             : 0.0;
                }
            }
            else
            {
                result +=
                    word ? static_cast<double>(word) * scaled_two_pow_64 : 0.0;
            }
        }
        return result;
    }

    __global__ void encode_kernel_compose(
        Complex64* complex_message, Data64* plaintext, Modulus64* modulus,
        Data64* Mi_inv, Data64* Mi, Data64* upper_half_threshold,
        Data64* decryption_modulus, int coeff_modulus_count, double scale,
        double two_pow_64, int* reverse_order, int n_power)
    {
        // One thread per coefficient: coefficient slot is the real part and
        // coefficient slot + N/2 the imaginary part of slot.
        extern __shared__ Data64 compose_shared[];
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int slot_count = (gridDim.x * blockDim.x) >> 1;
        int part = (idx >= slot_count) ? 1 : 0;
        int slot = idx - part * slot_count;

        double result = compose_coefficient(
            plaintext, slot + (part << (n_power - 1)), modulus, Mi_inv, Mi,
            upper_half_threshold, decryption_modulus, coeff_modulus_count,
            scale, two_pow_64, n_power, compose_shared + threadIdx.x,
            blockDim.x);

        int order = reverse_order[slot];
        if (part == 0)
        {
            complex_message[order].real() = result;
        }
        else
        {
            complex_message[order].imag() = result;
        }
    }

    __global__ void decode_kernel_coeff_ckks_compose(
        double* message, Data64* plaintext, Modulus64* modulus, Data64* Mi_inv,
        Data64* Mi, Data64* upper_half_threshold, Data64* decryption_modulus,
        int coeff_modulus_count, double scale, double two_pow_64, int n_power)
    {
        extern __shared__ Data64 compose_shared[];
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        message[idx] = compose_coefficient(
            plaintext, idx, modulus, Mi_inv, Mi, upper_half_threshold,
            decryption_modulus, coeff_modulus_count, scale, two_pow_64, n_power,
            compose_shared + threadIdx.x, blockDim.x);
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

    // m * factor modulo t lifted to limb z, centered, followed by the first
    // NTT stage.
    template <int LogN>
    __global__ void
    plain_lift_ntt_first_kernel(const Data64* message, Data64 factor,
                                Data64* output, const Data64* ntt_table,
                                Modulus64* modulus, Modulus64 plain_modulus)
    {
        using NTT = FusedNTT<LogN>;
        using Stage = typename NTT::ForwardFirst;
        Data64* shared_memory = Stage::shared_memory();

        const int r = blockIdx.z;
        const Modulus64 q = modulus[r];
        const Data64 t = plain_modulus.value;
        const gpuntt::ThreadEntries entries = Stage().entries();
#pragma unroll
        for (int e = 0; e < gpuntt::ThreadEntries::count; e++)
        {
            const int j = NTT::coefficient(entries, e);
            Data64 value = message[j];
            if (factor != 1)
            {
                value = OPERATOR_GPU_64::mult(value, factor, plain_modulus);
            }
            if (value > (t >> 1))
            {
                value = q.value - (t - value);
            }
            shared_memory[entries.position[e]] = value;
        }
        Stage().execute(shared_memory, ntt_table + (size_t(r) << LogN), q);
        NTT::template store<Stage>(shared_memory, output + (size_t(r) << LogN));
    }

    void plain_lift_ntt(const Data64* message, Data64 factor, Data64* output,
                        const Data64* ntt_table, Modulus64* modulus,
                        Modulus64 plain_modulus, int count, int n_power,
                        cudaStream_t stream)
    {
        dispatch_ring_size(n_power,
                           [&](auto log_n)
                           {
                               constexpr int LogN = decltype(log_n)::value;
                               using NTT = FusedNTT<LogN>;
                               launch_stage<typename NTT::ForwardFirst>(
                                   plain_lift_ntt_first_kernel<LogN>, count,
                                   stream, message, factor, output, ntt_table,
                                   modulus, plain_modulus);
                               HEONGPU_CUDA_CHECK(cudaGetLastError());

                               launch_stage<typename NTT::ForwardLast>(
                                   ntt_last_kernel<LogN>, count, stream, output,
                                   ntt_table, modulus);
                               HEONGPU_CUDA_CHECK(cudaGetLastError());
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

} // namespace heongpu
