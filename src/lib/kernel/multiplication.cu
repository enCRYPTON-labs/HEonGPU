// Copyright 2024-2026 Alişah Özcan
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#include <heongpu/kernel/multiplication.cuh>

namespace heongpu
{
    __global__ void cross_multiplication(Data64* in1, Data64* in2, Data64* out,
                                         Modulus64* modulus, int n_power,
                                         int decomp_size)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x; // ring size
        int idy = blockIdx.y; // decomp size + bsk size

        int location = idx + (idy << n_power);

        Data64 ct0_0 = in1[location];
        Data64 ct0_1 = in1[location + (decomp_size << n_power)];

        Data64 ct1_0 = in2[location];
        Data64 ct1_1 = in2[location + (decomp_size << n_power)];

        Data64 out_0 = OPERATOR_GPU_64::mult(ct0_0, ct1_0, modulus[idy]);
        Data64 out_1_0 = OPERATOR_GPU_64::mult(ct0_0, ct1_1, modulus[idy]);
        Data64 out_1_1 = OPERATOR_GPU_64::mult(ct0_1, ct1_0, modulus[idy]);
        Data64 out_2 = OPERATOR_GPU_64::mult(ct0_1, ct1_1, modulus[idy]);
        Data64 out_1 = OPERATOR_GPU_64::add(out_1_0, out_1_1, modulus[idy]);

        out[location] = out_0;
        out[location + (decomp_size << n_power)] = out_1;
        out[location + (decomp_size << (n_power + 1))] = out_2;
    }

    __global__ void threshold_kernel(Data64* plain_in, Data64* output,
                                     Modulus64* modulus,
                                     Data64* plain_upper_half_increment,
                                     Data64 plain_upper_half_threshold,
                                     int n_power, int decomp_size)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x; // ring size
        int block_y = blockIdx.y; // decomp_mod

        Data64 plain_reg = plain_in[idx];

        if (plain_reg >= plain_upper_half_threshold)
        {
            output[idx + (block_y << n_power)] = OPERATOR_GPU_64::add(
                plain_reg, plain_upper_half_increment[block_y],
                modulus[block_y]); // plain_reg +
                                   // plain_upper_half_increment[block_y];
        }
        else
        {
            output[idx + (block_y << n_power)] = plain_reg;
        }
    }

    __global__ void cipherplain_kernel(Data64* cipher, Data64* plain_in,
                                       Data64* output, Modulus64* modulus,
                                       int n_power, int decomp_size)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x; // ring size
        int block_y = blockIdx.y; // decomp_mod
        int block_z = blockIdx.z; // cipher size

        int index1 = idx + (block_y << n_power);
        int index2 = index1 + ((decomp_size << n_power) * block_z);

        output[index2] = OPERATOR_GPU_64::mult(cipher[index2], plain_in[index1],
                                               modulus[block_y]);
    }

    __global__ void cipherplain_multiplication_kernel(Data64* in1, Data64* in2,
                                                      Data64* out,
                                                      Modulus64* modulus,
                                                      int n_power)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x; // ring size
        int block_y = blockIdx.y; // rns count
        int block_z = blockIdx.z; // cipher count

        int location_ct =
            idx + (block_y << n_power) + ((gridDim.y * block_z) << n_power);
        int location_pt = idx + (block_y << n_power);

        Data64 ct = in1[location_ct];
        Data64 pt = in2[location_pt];

        ct = OPERATOR_GPU_64::mult(ct, pt, modulus[block_y]);
        out[location_ct] = ct;
    }

    __global__ void
    cipher_constant_plain_multiplication_kernel(Data64* in1, double in2,
                                                Data64* out, Modulus64* modulus,
                                                double two_pow_64, int n_power)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x; // ring size
        int block_y = blockIdx.y; // rns count
        int block_z = blockIdx.z; // cipher count

        int location_ct =
            idx + (block_y << n_power) + ((gridDim.y * block_z) << n_power);

        double message_r = in2;

        double coeff_double = round(message_r);
        bool is_negative = signbit(coeff_double);
        coeff_double = fabs(coeff_double);

        // Change Type
        Data64 coeff[2] = {
            static_cast<std::uint64_t>(fmod(coeff_double, two_pow_64)),
            static_cast<std::uint64_t>(coeff_double / two_pow_64)};

        Data64 pt;
        if (is_negative)
        {
            pt = OPERATOR_GPU_64::reduce(coeff, modulus[block_y]);
            pt = OPERATOR_GPU_64::sub(modulus[block_y].value, pt,
                                      modulus[block_y]);
        }
        else
        {
            pt = OPERATOR_GPU_64::reduce(coeff, modulus[block_y]);
        }

        Data64 ct = in1[location_ct];

        ct = OPERATOR_GPU_64::mult(ct, pt, modulus[block_y]);
        out[location_ct] = ct;
    }

    // Multiply-accumulate over the baby-step ciphertexts at positions
    // given by ct_indices[i].
    // ct_indices[i] is the baby-step index; the ciphertext offset is
    //   ct_indices[i] * ct_stride  (ct_stride = 2 * current_decomp_count * N).
    // Grid: dim3((n >> 8), pql_count, 2), 256
    __global__ void cipherplain_multiply_accumulate_indexed_kernel(
        Data64* baby_results, Data64* plaintexts, Data64* out,
        Modulus64* modulus, int* ct_indices, int iteration_count,
        int current_decomp_count, int first_decomp_count, int n_power)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int block_y = blockIdx.y;
        int block_z = blockIdx.z;

        int location_out =
            idx + (block_y << n_power) + ((gridDim.y * block_z) << n_power);
        int location_pt = idx + (block_y << n_power);

        int ct_stride = (current_decomp_count << (n_power + 1));
        int offset_pt = (first_decomp_count << n_power);

        Data64 sum_ctpt = 0ULL;
        for (int i = 0; i < iteration_count; i++)
        {
            int ct_offset = ct_indices[i] * ct_stride;
            Data64 ct = baby_results[location_out + ct_offset];
            Data64 pt = plaintexts[location_pt + (i * offset_pt)];
            Data64 mul_ctpt = OPERATOR_GPU_64::mult(ct, pt, modulus[block_y]);
            sum_ctpt =
                OPERATOR_GPU_64::add(sum_ctpt, mul_ctpt, modulus[block_y]);
        }

        out[location_out] = sum_ctpt;
    }

    __global__ void cipher_div_by_i_kernel(Data64* in1, Data64* out,
                                           Data64* ntt_table,
                                           Modulus64* modulus, int n_power)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x; // ring size
        int block_y = blockIdx.y; // rns count
        int block_z = blockIdx.z; // cipher count

        int location_ct =
            idx + (block_y << n_power) + ((gridDim.y * block_z) << n_power);
        int location_psi = 1 + (block_y << n_power);

        Data64 ct = in1[location_ct];
        Data64 psi = ntt_table[location_psi];

        if (idx < (1 << (n_power - 1)))
        {
            Data64 zero = 0;
            Data64 neg_psi = OPERATOR_GPU_64::sub(zero, psi, modulus[block_y]);
            ct = OPERATOR_GPU_64::mult(ct, neg_psi, modulus[block_y]);
        }
        else
        {
            ct = OPERATOR_GPU_64::mult(ct, psi, modulus[block_y]);
        }
        out[location_ct] = ct;
    }

    __global__ void cipher_mult_by_i_kernel(Data64* in1, Data64* out,
                                            Data64* ntt_table,
                                            Modulus64* modulus, int n_power)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x; // ring size
        int block_y = blockIdx.y; // rns count
        int block_z = blockIdx.z; // cipher count

        int location_ct =
            idx + (block_y << n_power) + ((gridDim.y * block_z) << n_power);
        int location_psi = 1 + (block_y << n_power);

        Data64 ct = in1[location_ct];
        Data64 psi = ntt_table[location_psi];

        if (idx < (1 << (n_power - 1)))
        {
            ct = OPERATOR_GPU_64::mult(ct, psi, modulus[block_y]);
        }
        else
        {
            Data64 zero = 0;
            Data64 neg_psi = OPERATOR_GPU_64::sub(zero, psi, modulus[block_y]);
            ct = OPERATOR_GPU_64::mult(ct, neg_psi, modulus[block_y]);
        }
        out[location_ct] = ct;
    }

    __global__ void cipher_mult_by_gaussian_integer_kernel(
        Data64* in1, Data64* real_rns, Data64* imag_rns, Data64* out,
        Data64* ntt_table, Modulus64* modulus, int n_power)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x; // ring size
        int block_y = blockIdx.y; // rns count
        int block_z = blockIdx.z; // cipher count

        int location_ct =
            idx + (block_y << n_power) + ((gridDim.y * block_z) << n_power);
        int location_psi = 1 + (block_y << n_power);

        Data64 ct = in1[location_ct];
        Data64 psi = ntt_table[location_psi];

        Data64 c_real = real_rns[block_y];
        Data64 c_imag = imag_rns[block_y];

        Data64 const_imag =
            OPERATOR_GPU_64::mult(c_imag, psi, modulus[block_y]);

        if (idx < (1 << (n_power - 1)))
        {
            Data64 scaled_const =
                OPERATOR_GPU_64::add(c_real, const_imag, modulus[block_y]);
            ct = OPERATOR_GPU_64::mult(ct, scaled_const, modulus[block_y]);
        }
        else
        {
            Data64 scaled_const =
                OPERATOR_GPU_64::sub(c_real, const_imag, modulus[block_y]);
            ct = OPERATOR_GPU_64::mult(ct, scaled_const, modulus[block_y]);
        }
        out[location_ct] = ct;
    }

    __global__ void cipher_add_by_gaussian_integer_kernel(
        Data64* in1, Data64* real_rns, Data64* imag_rns, Data64* out,
        Data64* ntt_table, Modulus64* modulus, int n_power)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x; // ring size
        int block_y = blockIdx.y; // rns count
        int block_z = blockIdx.z; // cipher count

        int location_ct =
            idx + (block_y << n_power) + ((gridDim.y * block_z) << n_power);
        int location_psi = 1 + (block_y << n_power);

        Data64 ct = in1[location_ct];
        Data64 psi = ntt_table[location_psi];

        Data64 c_real = real_rns[block_y];
        Data64 c_imag = imag_rns[block_y];

        Data64 const_imag =
            OPERATOR_GPU_64::mult(c_imag, psi, modulus[block_y]);

        if (block_z == 0)
        {
            if (idx < (1 << (n_power - 1)))
            {
                Data64 scaled_const =
                    OPERATOR_GPU_64::add(c_real, const_imag, modulus[block_y]);
                ct = OPERATOR_GPU_64::add(ct, scaled_const, modulus[block_y]);
            }
            else
            {
                Data64 scaled_const =
                    OPERATOR_GPU_64::sub(c_real, const_imag, modulus[block_y]);
                ct = OPERATOR_GPU_64::add(ct, scaled_const, modulus[block_y]);
            }
        }
        out[location_ct] = ct;
    }

    __global__ void cipher_mult_by_gaussian_integer_and_add_kernel(
        Data64* in1, Data64* real_rns, Data64* imag_rns, Data64* accumulator,
        Data64* ntt_table, Modulus64* modulus, int n_power)
    {
        int idx = blockIdx.x * blockDim.x + threadIdx.x; // ring size
        int block_y = blockIdx.y; // rns count
        int block_z = blockIdx.z; // cipher count (for ct0, ct1, etc.)

        int location_ct =
            idx + (block_y << n_power) + ((gridDim.y * block_z) << n_power);
        int location_psi = 1 + (block_y << n_power);

        Data64 ct = in1[location_ct];
        Data64 acc = accumulator[location_ct];
        Data64 psi = ntt_table[location_psi];

        Data64 c_real = real_rns[block_y];
        Data64 c_imag = imag_rns[block_y];

        Data64 const_imag =
            OPERATOR_GPU_64::mult(c_imag, psi, modulus[block_y]);

        Data64 mult_result;
        if (idx < (1 << (n_power - 1)))
        {
            Data64 scaled_const =
                OPERATOR_GPU_64::add(c_real, const_imag, modulus[block_y]);
            mult_result =
                OPERATOR_GPU_64::mult(ct, scaled_const, modulus[block_y]);
        }
        else
        {
            Data64 scaled_const =
                OPERATOR_GPU_64::sub(c_real, const_imag, modulus[block_y]);
            mult_result =
                OPERATOR_GPU_64::mult(ct, scaled_const, modulus[block_y]);
        }

        accumulator[location_ct] =
            OPERATOR_GPU_64::add(acc, mult_result, modulus[block_y]);
    }

} // namespace heongpu