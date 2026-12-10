// Copyright 2024-2026 Alişah Özcan
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#include <heongpu/kernel/multiplication.cuh>
#include <heongpu/kernel/ntt.cuh>
#include <heongpu/util/util.cuh>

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

    __global__ void
    cipherplain_multiply_add_kernel(const Data64* cipher, const Data64* plain,
                                    const Data64* addend, Data64* output,
                                    Modulus64* modulus, int cipher_count,
                                    int addend_count, int n_power)
    {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int limb = blockIdx.y;
        const int component = blockIdx.z;
        const Modulus64 q = modulus[limb];

        const Data64 product = OPERATOR_GPU_64::mult(
            cipher[((size_t(component) * cipher_count + limb) << n_power) +
                   idx],
            plain[(size_t(limb) << n_power) + idx], q);
        output[((size_t(component) * gridDim.y + limb) << n_power) + idx] =
            OPERATOR_GPU_64::add(
                product,
                addend[((size_t(component) * addend_count + limb) << n_power) +
                       idx],
                q);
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

    void multiply_c2_intt(const Data64* in1, const Data64* in2, Data64* output,
                          const Data64* intt_table, Modulus64* modulus,
                          const Data64* n_inverse, int count, int n_power,
                          cudaStream_t stream)
    {
        dispatch_ring_size(
            n_power,
            [&](auto log_n)
            {
                constexpr int LogN = decltype(log_n)::value;
                using NTT = FusedNTT<LogN>;
                launch_stage<typename NTT::InverseFirst>(
                    multiply_c2_intt_first_kernel<LogN>, count, stream, in1,
                    in2, output, intt_table, modulus, count);
                HEONGPU_CUDA_CHECK(cudaGetLastError());

                launch_stage<typename NTT::InverseLast>(
                    intt_last_kernel<LogN>, count, stream, output, intt_table,
                    modulus, n_inverse, count);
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
                    intt_last_kernel<LogN>, 2 * decomp_size, stream, output,
                    intt_table, modulus, n_inverse, decomp_size);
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

} // namespace heongpu