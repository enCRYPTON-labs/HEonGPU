// Copyright 2024-2026 Alişah Özcan
// Copyright 2026 enCRYPTON-Labs
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#ifndef HEONGPU_KEYGENERATION_H
#define HEONGPU_KEYGENERATION_H

#include "gpuntt/common/common.cuh"
#include <curand_kernel.h>
#include "cuda_runtime.h"
#include "gpuntt/common/modular_arith.cuh"
#include <heongpu/util/util.cuh>
#include <heongpu/kernel/small_ntt.cuh>

namespace heongpu
{
    // Secret Key Generation
    __global__ void secretkey_gen_kernel(int* secret_key,
                                         int* nonzero_positions,
                                         int* nonzero_values,
                                         int hamming_weight);

    __global__ void secretkey_rns_kernel(int* input, Data64* output,
                                         Modulus64* modulus, int n_power,
                                         int rns_mod_count);

    // Public Key Generation

    __global__ void publickey_gen_kernel(Data64* public_key, Data64* secret_key,
                                         Data64* error_poly, Data64* a_poly,
                                         Modulus64* modulus, int n_power,
                                         int rns_mod_count);

    __global__ void threshold_pk_addition(Data64* pk1, Data64* pk2,
                                          Data64* pkout, Modulus64* modulus,
                                          int n_power, bool first);

    // Multiplies the error polynomials (block y: limb of rns_mod_count, block
    // z: polynomial) by the plaintext modulus t < every prime, for the keys
    // of BGV.
    __global__ void error_plain_modulus_kernel(Data64* error,
                                               Modulus64* modulus,
                                               Data64 plain_modulus,
                                               int n_power, int rns_mod_count);

    // Relinearization Key Generation

    __global__ void multi_party_relinkey_piece_stage_II_kernel(
        Data64* rk_1, Data64* rk_2, Data64* sk, Data64* u, Data64* e0,
        Data64* e1, Modulus64* modulus, int n_power, int rns_mod_count,
        int decomp_mod_count);

    __global__ void multi_party_relinkey_piece_stage_I_kernel(
        Data64* rk, Data64* sk, Data64* a, Data64* u, Data64* e0, Data64* e1,
        Modulus64* modulus, Data64* factor, int* Sk_pair, int n_power,
        int l_tilda, int d, int Q_size, int P_size);

    __global__ void
    multi_party_relinkey_stage_I_kernel(Data64* rk_in, Data64* rk_out,
                                        Modulus64* modulus, int n_power,
                                        int Q_prime_size, int l, bool first);

    __global__ void
    multi_party_relinkey_stage_II_kernel(Data64* rk1, Data64* rk2,
                                         Data64* rk_out, Modulus64* modulus,
                                         int n_power, int Q_prime_size, int l);

    __global__ void
    multi_party_relinkey_stage_II_kernel(Data64* rk_in, Data64* rk_out,
                                         Modulus64* modulus, int n_power,
                                         int Q_prime_size, int l);

    __global__ void relinkey_gen_II_kernel(
        Data64* relin_key_temp, Data64* secret_key, Data64* error_poly,
        Data64* a_poly, Modulus64* modulus, Data64* factor, int* Sk_pair,
        int n_power, int l_tilda, int d, int Q_size, int P_size);

    // Galois Key Generation

    int steps_to_galois_elt(int steps, int coeff_count, int group_order);

    __device__ int bitreverse_gpu(int index, int n_power);

    __device__ int permutation(int index, int galois_elt, int coeff_count,
                               int n_power);

    __global__ void galoiskey_gen_II_kernel(
        Data64* galois_key_temp, Data64* secret_key, Data64* error_poly,
        Data64* a_poly, Modulus64* modulus, Data64* factor, int galois_elt,
        int* Sk_pair, int n_power, int l_tilda, int d, int Q_size, int P_size);

    __global__ void multi_party_galoiskey_gen_kernel(
        Data64* gk_1, Data64* gk_2, Modulus64* modulus, int n_power,
        int rns_mod_count, int decomp_mod_count, bool first);

    // Switch Key Generation

    __global__ void switchkey_gen_II_kernel(
        Data64* switch_key, Data64* new_secret_key, Data64* old_secret_key,
        Data64* error_poly, Data64* a_poly, Modulus64* modulus, Data64* factor,
        int* Sk_pair, int n_power, int l_tilda, int d, int Q_size, int P_size);

    __global__ void tfhe_generate_switchkey_kernel(
        const int32_t* sk_rlwe, const int32_t* sk_lwe, const double* noise,
        int32_t* input_a, int32_t* output_b, int n, int base_bit, int length);

    __global__ void tfhe_convert_rlwekey_ntt_domain_kernel(
        Data64* key_out, int32_t* key_in,
        const Data64* __restrict__ forward_root_of_unity_table,
        const Modulus64 modulus, int N);

    __global__ void tfhe_generate_bootkey_kernel(
        const Data64* sk_rlwe, const int32_t* sk_lwe, int32_t* boot_key,
        const Data64* __restrict__ forward_root_of_unity_table,
        const Data64* __restrict__ inverse_root_of_unity_table,
        const Data64 n_inverse, const Modulus64 modulus, int N, int k,
        int bk_bit, int bk_length);

    __global__ void tfhe_convert_bootkey_ntt_domain_kernel(
        Data64* key_out, int32_t* key_in,
        const Data64* __restrict__ forward_root_of_unity_table,
        const Modulus64 modulus, int N, int k, int bk_length);

} // namespace heongpu
#endif // HEONGPU_KEYGENERATION_H
