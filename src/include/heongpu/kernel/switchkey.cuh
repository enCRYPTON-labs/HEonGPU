// Copyright 2024-2026 Alişah Özcan
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#ifndef HEONGPU_SWITCHKEY_H
#define HEONGPU_SWITCHKEY_H

#include "cuda_runtime.h"
#include "gpuntt/common/modular_arith.cuh"

namespace heongpu
{
    __global__ void keyswitch_multiply_accumulate_leveled_kernel(
        Data64* input, const Data64* __restrict__ relinkey, Data64* output,
        Modulus64* modulus, int first_rns_mod_count,
        int current_decomp_mod_count, int current_rns_mod_count,
        int iteration_count1, int iteration_count2, int level, int n_power);

    // The ModUp tables of decompose_ntt at a level: base conversion of the
    // digits of several primes (I_j primes from I_location for digit j) with
    // Shoup constants. Without base_change_matrix every digit is one prime.
    struct DecompositionTables
    {
        const Data64* base_change_matrix = nullptr;
        const Data64* base_change_matrix_shoup = nullptr;
        const Data64* Mi_inv = nullptr;
        const Data64* prod = nullptr;
        const Data64* prod_shoup = nullptr;
        const int* I_j = nullptr;
        const int* I_location = nullptr;
    };

    /**
     * @brief ModUp of c1 (count limbs in coefficient form) to the extended
     * basis Q_l * P (extended limbs; limb r has prime r, or r + depth for the
     * P primes) and the NTT of each digit limb. digits gets digit_count x
     * extended polynomials; without last_stage only the first NTT stage is
     * done, for keyswitch_multiply_accumulate_ntt. Digits of one prime are
     * lifted to their centered representative.
     */
    void decompose_ntt(const Data64* c1, Data64* digits,
                       const Data64* ntt_table, Modulus64* modulus,
                       const DecompositionTables& tables, int digit_count,
                       int count, int extended, int depth, bool last_stage,
                       int n_power, cudaStream_t stream);

    /**
     * @brief Ends the NTT of digits from decompose_ntt without last_stage
     * (with digits_complete: digits already in the NTT domain) and
     * multiplies them with the key (digit_count x 2 x key_extended limbs),
     * summed over the digits: output gets 2 x extended limbs in the NTT
     * domain, as keyswitch_multiply_accumulate_leveled_kernel does, or after
     * the first INTT stage with inverse_first (for divide_round_lastq_intt).
     */
    void keyswitch_multiply_accumulate_ntt(
        const Data64* digits, const Data64* key, Data64* output,
        const Data64* ntt_table, const Data64* intt_table, Modulus64* modulus,
        int digit_count, int count, int extended, int depth, int key_extended,
        bool digits_complete, bool inverse_first, int n_power,
        cudaStream_t stream);

    // The scaled BFV plaintext m * floor(q/t) + round(m * (Q mod t) / t)
    // that encryption adds; message == nullptr adds nothing.
    struct BFVScaledPlaintext
    {
        const Data64* message = nullptr;
        const Data64* coeffdiv_plain = nullptr;
        Modulus64 plain_modulus;
        Data64 Q_mod_t = 0;
        Data64 upper_threshold = 0;
    };

    /**
     * @brief ModDown in coefficient form after the INTT: input holds
     * 2 x (count + dropped_count) limbs after the first INTT stage, as
     * keyswitch_multiply_accumulate_ntt leaves them with inverse_first. Ends
     * the INTT, adds error (coefficient form, layout of input) if given and
     * divides by the dropped primes as
     * divide_round_lastq_extended_leveled_kernel does; then adds limb i of ct
     * (coefficient form) for the first ct_components components and plain to
     * component 0. With galois_elt != 0 the result is permuted by the
     * automorphism of galois_elt. output may be ct unless the result is
     * permuted. temp holds 2 * dropped_count polynomials.
     */
    void divide_round_lastq_intt(const Data64* input, const Data64* error,
                                 const Data64* ct, Data64* output, Data64* temp,
                                 const Data64* intt_table, Modulus64* modulus,
                                 const Data64* n_inverse, const Data64* half,
                                 const Data64* half_mod, const Data64* inverse,
                                 const BFVScaledPlaintext& plain,
                                 int dropped_first, int dropped_count,
                                 int location_step, int count,
                                 int ct_components, int galois_elt, int n_power,
                                 cudaStream_t stream);

    /**
     * @brief ModDown in the NTT domain: divides the two components of a
     * ciphertext by dropped_count primes with rounding, as
     * divide_round_lastq_extended_leveled_kernel does in coefficient form.
     *
     * input holds 2 x stride limbs in the NTT domain; limbs 0 to count - 1
     * are kept and the last dropped_count limbs, modulo the primes
     * dropped_first, ..., are dropped (half, half_mod, inverse and
     * location_step as for that kernel). error, if given, is added before
     * the division (coefficient form, layout of input). Limb i of component
     * c of output gets the result, plus limb i of ct for the first
     * ct_components components. With galois_elt_inverse != 0 the result is
     * permuted by the automorphism of the inverse of galois_elt_inverse
     * modulo 2N. output may be ct unless the result is permuted. temp holds
     * 2 * (count + dropped_count) polynomials.
     */
    void divide_round_lastq_ntt(const Data64* input, const Data64* error,
                                const Data64* ct, Data64* output, Data64* temp,
                                const Data64* ntt_table,
                                const Data64* intt_table, Modulus64* modulus,
                                const Data64* n_inverse, const Data64* half,
                                const Data64* half_mod, const Data64* inverse,
                                int dropped_first, int dropped_count,
                                int location_step, int count, int stride,
                                int ct_components, int galois_elt_inverse,
                                int n_power, cudaStream_t stream);

    __global__ void divide_round_lastq_extended_leveled_kernel(
        Data64* input, Data64* output, Modulus64* modulus, Data64* half,
        Data64* half_mod, Data64* last_q_modinv, int n_power, int Q_prime_size,
        int Q_size, int first_Q_prime_size, int first_Q_size, int P_size);

    // TODO: Find efficient way!
    __global__ void global_memory_replace_kernel(Data64* input, Data64* output,
                                                 int n_power);

    __global__ void
    global_memory_replace_offset_kernel(Data64* input, Data64* output,
                                        int current_decomposition_count,
                                        int n_power);

    __global__ void negacyclic_shift_poly_coeffmod_kernel(Data64* cipher_in,
                                                          Data64* cipher_out,
                                                          Modulus64* modulus,
                                                          int shift,
                                                          int n_power);

    ////////////////////////////////////////
    // Double Hoisting Kernels

    // NTT-domain Galois automorphism: permutes NTT slots directly,
    // avoiding the INTT->coeff-permute->NTT round trip.
    // perm_table: precomputed gather indices of size N, where
    //   perm(j) = br((galois_elt * (2*br(j)+1) % 2N - 1) / 2)
    // Grid: dim3((n >> 8), pql_count, 2), 256
    __global__ void galois_permute_ntt_pql_kernel(Data64* input, Data64* output,
                                                  int galois_elt, int n_power,
                                                  int pql_count);

    __global__ void broadcast_scale_P_kernel(Data64* c_ntt, Data64* output,
                                             Data64* P_mod_q,
                                             Modulus64* pq_modulus, int n_power,
                                             int current_decomp_count,
                                             int pql_count);

    __global__ void addition_pql_kernel(Data64* in1, Data64* in2, Data64* out,
                                        Modulus64* pq_modulus, int n_power,
                                        int pql_count);

    ////////////////////////////////////////
    // Optimized Hoisting-Rotations

    ///////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////////////////////////////////////////////////////

} // namespace heongpu
#endif // HEONGPU_SWITCHKEY_H
