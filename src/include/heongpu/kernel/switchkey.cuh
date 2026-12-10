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

    /**
     * @brief The ModUp tables of decompose_ntt at a level: base conversion of
     * the digits of several primes (I_j primes from I_location for digit j)
     * with Shoup constants. Without base_change_matrix every digit is one
     * prime.
     */
    struct DecompositionTables
    {
        /// Base conversion matrix.
        const Data64* base_change_matrix = nullptr;
        /// Shoup constants of base_change_matrix.
        const Data64* base_change_matrix_shoup = nullptr;
        /// (D_j / q_i)^-1 mod q_i, D_j the product of the primes of digit j.
        const Data64* Mi_inv = nullptr;
        /// D_j modulo each prime of the extended basis.
        const Data64* prod = nullptr;
        /// Shoup constants of prod.
        const Data64* prod_shoup = nullptr;
        /// Primes of each digit.
        const int* I_j = nullptr;
        /// First prime of each digit.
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

    /**
     * @brief The scaled BFV plaintext m * floor(q/t) + round(m * (Q mod t) /
     * t) that encryption adds; message == nullptr adds nothing.
     */
    struct BFVScaledPlaintext
    {
        /// Message m modulo t.
        const Data64* message = nullptr;
        /// floor(q_i / t) per prime.
        const Data64* coeffdiv_plain = nullptr;
        /// Plaintext modulus t.
        Modulus64 plain_modulus;
        /// Q mod t.
        Data64 Q_mod_t = 0;
        /// Rounding threshold, (t + 1) / 2.
        Data64 upper_threshold = 0;
    };

    /**
     * @brief ModDown in coefficient form after the INTT: input holds
     * components x (count + dropped_count) limbs after the first INTT stage,
     * as keyswitch_multiply_accumulate_ntt leaves them with inverse_first.
     * Ends the INTT, adds error (coefficient form, layout of input) if given
     * and divides by the dropped primes with rounding, one prime per step
     * from the last (half, half_mod, inverse and location_step as for
     * divide_round_lastq_ntt); then adds limb i of ct (coefficient form) for
     * the first ct_components components and plain to component 0. With
     * galois_elt != 0 the result is permuted by the automorphism of
     * galois_elt. output may be ct unless the result is permuted. temp holds
     * components * dropped_count polynomials.
     */
    void divide_round_lastq_intt(const Data64* input, const Data64* error,
                                 const Data64* ct, Data64* output, Data64* temp,
                                 const Data64* intt_table, Modulus64* modulus,
                                 const Data64* n_inverse, const Data64* half,
                                 const Data64* half_mod, const Data64* inverse,
                                 const BFVScaledPlaintext& plain,
                                 int dropped_first, int dropped_count,
                                 int location_step, int count, int components,
                                 int ct_components, int galois_elt, int n_power,
                                 cudaStream_t stream);

    /// Most baby steps of one bsgs_baby_steps launch.
    constexpr int kMaxBabySteps = 8;

    /**
     * @brief Baby steps of BSGS for bsgs_baby_steps.
     */
    struct BSGSBabySteps
    {
        /// Galois keys, nullptr for the step without rotation.
        const Data64* keys[kMaxBabySteps] = {};
        /// Outputs, 2 x extended limbs each.
        Data64* outputs[kMaxBabySteps] = {};
        /// Inverse Galois elements of the rotations.
        int galois_elt_inverse[kMaxBabySteps] = {};
        int count = 0; ///< Number of baby steps.
    };

    /**
     * @brief Inner product of a giant step of BSGS: sum over k of
     * baby[indices[k]] * plaintexts[k] (NTT domain).
     */
    struct BSGSInnerProduct
    {
        /// Baby steps, 2 x extended limbs each.
        const Data64* baby = nullptr;
        /// Plaintexts, extended limbs each.
        const Data64* plaintexts = nullptr;
        /// Baby step of each plaintext.
        const int* indices = nullptr;
        /// Number of terms.
        int count = 0;
    };

    /**
     * @brief Baby steps of BSGS from the digits of c1 (NTT domain, from
     * decompose_ntt with last_stage) and c (count limbs per component, NTT
     * domain): key products, P * c0 and the automorphism in one pass over the
     * digits. P_mod_q holds P modulo the first count primes.
     */
    void bsgs_baby_steps(const Data64* digits, const Data64* c,
                         const Data64* P_mod_q, const BSGSBabySteps& steps,
                         Modulus64* modulus, int digit_count, int count,
                         int extended, int depth, int key_extended, int n_power,
                         cudaStream_t stream);

    /**
     * @brief Inner product of a giant step for both components (2 x extended
     * limbs), stored to output or added to it with accumulate.
     */
    void bsgs_inner_product(const BSGSInnerProduct& inner, Data64* output,
                            bool accumulate, Modulus64* modulus, int count,
                            int extended, int depth, int n_power,
                            cudaStream_t stream);

    /**
     * @brief Inner product of a giant step (extended limbs per component):
     * component 0 to u0, component 1 to u1 after the first INTT stage, for
     * divide_round_lastq_intt.
     */
    void bsgs_inner_product_intt(const BSGSInnerProduct& inner, Data64* u0,
                                 Data64* u1, const Data64* intt_table,
                                 Modulus64* modulus, int count, int extended,
                                 int depth, int n_power, cudaStream_t stream);

    /**
     * @brief Giant step of BSGS: ends the NTT of digits (decompose_ntt without
     * last_stage), multiplies them with the key, adds addend (extended
     * limbs) to component 0, applies the automorphism whose inverse is
     * galois_elt_inverse and adds the result to accumulator (2 x extended
     * limbs, NTT domain).
     */
    void keyswitch_multiply_accumulate_rotate_ntt(
        const Data64* digits, const Data64* key, Data64* accumulator,
        const Data64* addend, int galois_elt_inverse, const Data64* ntt_table,
        Modulus64* modulus, int digit_count, int count, int extended, int depth,
        int key_extended, int n_power, cudaStream_t stream);

    /**
     * @brief ModDown in the NTT domain: divides the two components of a
     * ciphertext by dropped_count primes with rounding, one prime per step
     * from the last, with the result of the division in coefficient form.
     *
     * input holds 2 x stride limbs in the NTT domain; limbs 0 to count - 1
     * are kept and the last dropped_count limbs, modulo the primes
     * dropped_first, ..., are dropped (half: [p/2] per step; half_mod and
     * inverse: [p/2] and p^-1 modulo the kept primes, at offsets that grow by
     * location_step - 1 - step). error, if given, is added before
     * the division (coefficient form, layout of input). Limb i of component
     * c of output gets the result, plus limb i of ct for the first
     * ct_components components; with ct2, the c0 and c1 of ct * ct2 (count
     * limbs per component, NTT domain) instead. With galois_elt_inverse != 0
     * the result is
     * permuted by the automorphism of the inverse of galois_elt_inverse
     * modulo 2N. output may be ct unless the result is permuted. temp holds
     * 2 * (count + dropped_count) polynomials.
     *
     * With plain_modulus t != 0 it is the ModDown of BGV, whose result is
     * t * ModDown(t^-1 * input + error): n_inverse then holds
     * n^-1 * t^-1, and the subtracted multiple of the dropped primes is
     * divisible by t, so that the message modulo t is kept. message (BGV,
     * n values modulo t, coefficient form), if given, is lifted to the
     * centered values and added to component 0 of the result.
     */
    void divide_round_lastq_ntt(
        const Data64* input, const Data64* error, const Data64* ct,
        const Data64* ct2, Data64* output, Data64* temp,
        const Data64* ntt_table, const Data64* intt_table, Modulus64* modulus,
        const Data64* n_inverse, const Data64* half, const Data64* half_mod,
        const Data64* inverse, int dropped_first, int dropped_count,
        int location_step, int count, int stride, int ct_components,
        int galois_elt_inverse, int n_power, cudaStream_t stream,
        Data64 plain_modulus = 0, const Data64* message = nullptr);

    /**
     * @brief divide_round_lastq_ntt without error and permutation, with ct
     * (or ct * ct2) added to both components, followed by the rescaling by
     * the last kept prime count - 1 (rescale_half, rescale_half_mod and
     * rescale_inverse as half, half_mod and inverse for that prime). With
     * doubled, the ModDown result r is replaced by 2 * r before the
     * rescaling, and constant (count limbs, NTT domain) if given is added to
     * its component 0; with after_rescale both apply to the rescaled result
     * instead (count - 1 limbs of constant). The result equals the
     * operations one after the other; output gets count - 1 limbs per
     * component. temp holds 2 * (count + dropped_count) polynomials.
     */
    void divide_round_lastq_rescale_ntt(
        const Data64* input, const Data64* ct, const Data64* ct2,
        Data64* output, Data64* temp, const Data64* ntt_table,
        const Data64* intt_table, Modulus64* modulus, const Data64* n_inverse,
        const Data64* half, const Data64* half_mod, const Data64* inverse,
        const Data64* rescale_half, const Data64* rescale_half_mod,
        const Data64* rescale_inverse, bool doubled, const Data64* constant,
        bool after_rescale, int dropped_first, int dropped_count,
        int location_step, int count, int stride, int n_power,
        cudaStream_t stream);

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

    ////////////////////////////////////////
    // Optimized Hoisting-Rotations

    ///////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////////////////////////////////////////////////////
    ///////////////////////////////////////////////////////////////////////////////

} // namespace heongpu
#endif // HEONGPU_SWITCHKEY_H
