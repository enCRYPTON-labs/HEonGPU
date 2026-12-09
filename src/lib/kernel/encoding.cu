// Copyright 2024-2026 Alişah Özcan
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#include <heongpu/kernel/encoding.cuh>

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

    __global__ void encode_kernel_int_ckks_conversion(Data64* plaintext,
                                                      std::int64_t message,
                                                      Modulus64* modulus,
                                                      int n_power)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x; // ring_size
        int block_y = blockIdx.y;
        int location = idx + (block_y << n_power);

        Modulus64 mod = modulus[block_y];
        std::int64_t message_r = message;

        if (message < 0)
        {
            message_r = message_r + mod.value;
            Data64 message_d = static_cast<Data64>(message_r);
            message_d = OPERATOR_GPU_64::reduce_forced(message_d, mod);
            plaintext[location] = message_d;
        }
        else
        {
            Data64 message_d = static_cast<Data64>(message_r);
            message_d = OPERATOR_GPU_64::reduce_forced(message_d, mod);
            plaintext[location] = message_d;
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

} // namespace heongpu
