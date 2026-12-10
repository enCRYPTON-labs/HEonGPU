// Copyright 2024-2026 Alişah Özcan
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#ifndef HEONGPU_MULTIPLICATION_H
#define HEONGPU_MULTIPLICATION_H

#include "cuda_runtime.h"
#include "gpuntt/common/modular_arith.cuh"
#include <heongpu/kernel/defines.h>

namespace heongpu
{
    // Homomorphic Multiplication Kernels

    __global__ void cross_multiplication(Data64* in1, Data64* in2, Data64* out,
                                         Modulus64* modulus, int n_power,
                                         int decomp_size);

    __global__ void threshold_kernel(Data64* plain_in, Data64* output,
                                     Modulus64* modulus,
                                     Data64* plain_upper_half_increment,
                                     Data64 plain_upper_half_threshold,
                                     int n_power, int decomp_size);

    /**
     * @brief The tables of the BFV ciphertext product (BEHZ) from the
     * context: the Q moduli, the Bsk moduli (m_sk last), m_tilde, the
     * Q * Bsk moduli of the NTT and the base conversion constants.
     */
    struct BFVMultiplicationTables
    {
        /// Q primes.
        Modulus64* q_modulus;
        /// Bsk primes, m_sk last.
        Modulus64* bsk_modulus;
        /// Q primes followed by the Bsk primes.
        Modulus64* q_bsk_modulus;
        /// NTT table of the Q * Bsk primes.
        const Data64* q_bsk_ntt_table;
        /// INTT table of the Q * Bsk primes.
        const Data64* q_bsk_intt_table;
        /// n^-1 modulo the Q * Bsk primes.
        const Data64* q_bsk_n_inverse;
        /// Modulus m_tilde of the Montgomery reduction.
        Modulus64 m_tilde;
        /// Q^-1 mod m_tilde.
        Data64 inv_prod_q_mod_m_tilde;
        /// m_tilde^-1 modulo the Bsk primes.
        const Data64* inv_m_tilde_mod_bsk;
        /// Q modulo the Bsk primes.
        const Data64* prod_q_mod_bsk;
        /// Base conversion matrix from Q to Bsk.
        const Data64* base_change_matrix_bsk;
        /// Shoup constants of base_change_matrix_bsk.
        const Data64* base_change_matrix_bsk_shoup;
        /// Base conversion row from Q to m_tilde.
        const Data64* base_change_matrix_m_tilde;
        /// (Q / q_i)^-1 mod q_i.
        const Data64* inv_punctured_prod_mod_q;
        /// Plaintext modulus t.
        Modulus64 plain_modulus;
        /// Q^-1 modulo the Bsk primes.
        const Data64* inv_prod_q_mod_bsk;
        /// (B / b_i)^-1 mod b_i for the B primes of Bsk.
        const Data64* inv_punctured_prod_mod_b;
        /// Base conversion matrix from B to Q.
        const Data64* base_change_matrix_q;
        /// Shoup constants of base_change_matrix_q.
        const Data64* base_change_matrix_q_shoup;
        /// Base conversion row from B to m_sk.
        const Data64* base_change_matrix_m_sk;
        /// B^-1 mod m_sk.
        Data64 inv_prod_b_mod_m_sk;
        /// B modulo the Q primes.
        const Data64* prod_b_mod_q;
        /// Number of Q primes.
        int q_size;
        /// Number of Bsk primes.
        int bsk_size;
    };

    /**
     * @brief Product of two BFV ciphertexts in coefficient form (BEHZ):
     * the extension of both to Q * Bsk, the tensor product in the NTT domain
     * and the scaling by t/Q back to Q (Shenoy-Kumaresan). output gets
     * 3 x q_size limbs; temp holds 7 x (q_size + bsk_size) polynomials.
     */
    void bfv_multiplication_ntt(const Data64* in1, const Data64* in2,
                                Data64* output, Data64* temp,
                                const BFVMultiplicationTables& tables,
                                int n_power, cudaStream_t stream);

    /**
     * @brief Coefficient form of the c2 of the product of in1 and in2 (count
     * limbs per component, NTT domain), as the INTT of [a1 * b1]_q.
     */
    void multiply_c2_intt(const Data64* in1, const Data64* in2, Data64* output,
                          const Data64* intt_table, Modulus64* modulus,
                          const Data64* n_inverse, int count, int n_power,
                          cudaStream_t stream);

    /**
     * @brief Product of a ciphertext and a plaintext, both in coefficient
     * form, through the NTT domain: the plaintext (modulo t) is lifted to the
     * Q moduli as threshold_kernel does. temp holds 3 * decomp_size
     * polynomials.
     */
    void cipherplain_multiplication_ntt(
        const Data64* cipher, const Data64* plain, Data64* output, Data64* temp,
        const Data64* ntt_table, const Data64* intt_table, Modulus64* modulus,
        const Data64* n_inverse, const Data64* plain_upper_half_increment,
        Data64 plain_upper_half_threshold, int decomp_size, int n_power,
        cudaStream_t stream);

    __global__ void cipherplain_kernel(Data64* cipher, Data64* plain_in,
                                       Data64* output, Modulus64* modulus,
                                       int n_power, int decomp_size);

    __global__ void cipherplain_multiplication_kernel(Data64* in1, Data64* in2,
                                                      Data64* out,
                                                      Modulus64* modulus,
                                                      int n_power);

    __global__ void
    cipher_constant_plain_multiplication_kernel(Data64* in1, double in2,
                                                Data64* out, Modulus64* modulus,
                                                double two_pow_64, int n_power);

    // output = cipher * plain + addend for the first gridDim.y limbs of both
    // components (cipher_count and addend_count limbs per component; output
    // may be addend).
    __global__ void
    cipherplain_multiply_add_kernel(const Data64* cipher, const Data64* plain,
                                    const Data64* addend, Data64* output,
                                    Modulus64* modulus, int cipher_count,
                                    int addend_count, int n_power);

    __global__ void cipher_div_by_i_kernel(Data64* in1, Data64* out,
                                           Data64* ntt_table,
                                           Modulus64* modulus, int n_power);

    __global__ void cipher_mult_by_i_kernel(Data64* in1, Data64* out,
                                            Data64* ntt_table,
                                            Modulus64* modulus, int n_power);

    __global__ void cipher_mult_by_gaussian_integer_kernel(
        Data64* in1, Data64* real_rns, Data64* imag_rns, Data64* out,
        Data64* ntt_table, Modulus64* modulus, int n_power);

    __global__ void cipher_add_by_gaussian_integer_kernel(
        Data64* in1, Data64* real_rns, Data64* imag_rns, Data64* out,
        Data64* ntt_table, Modulus64* modulus, int n_power);

} // namespace heongpu
#endif // HEONGPU_MULTIPLICATION_H
