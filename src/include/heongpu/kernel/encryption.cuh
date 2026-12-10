// Copyright 2024-2026 Alişah Özcan
// Copyright 2026 enCRYPTON-Labs
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#ifndef HEONGPU_ENCRYPTION_H
#define HEONGPU_ENCRYPTION_H

#include "gpuntt/common/common.cuh"
#include "cuda_runtime.h"
#include "gpuntt/common/modular_arith.cuh"
#include <curand_kernel.h>
#include <heongpu/util/util.cuh>
#include <heongpu/kernel/switchkey.cuh>

namespace heongpu
{
    /**
     * @brief CKKS encryption with the public key in the NTT domain: u (Q'
     * limbs, coefficient form, transformed in place) times the public key,
     * plus error (2 x Q' limbs, coefficient form), divided by P, plus the
     * plaintext (count limbs) in component 0. output gets 2 x count limbs;
     * temp holds 2 x (Q' + count + p_size) polynomials. With plain_modulus
     * != 0 the ModDown is that of BGV (see divide_round_lastq_ntt), which
     * gives t * error instead of error, and message (n values modulo t) is
     * added instead of plaintext (nullptr then).
     */
    void public_key_encryption_ntt(
        Data64* u, const Data64* error, const Data64* public_key,
        const Data64* plaintext, Data64* output, Data64* temp,
        const Data64* ntt_table, const Data64* intt_table, Modulus64* modulus,
        const Data64* n_inverse, const Data64* half, const Data64* half_mod,
        const Data64* inverse, int count, int q_size, int p_size, int n_power,
        cudaStream_t stream, Data64 plain_modulus = 0,
        const Data64* message = nullptr);

    /**
     * @brief BFV public-key encryption: u (Q' limbs, coefficient form,
     * transformed in place) times the public key, plus error (2 x Q' limbs),
     * divided by P, plus the scaled plaintext in component 0. temp holds
     * 2 x (Q' + p_size) polynomials.
     */
    void public_key_encryption_intt(
        Data64* u, const Data64* error, const Data64* public_key,
        const BFVScaledPlaintext& plain, Data64* output, Data64* temp,
        const Data64* ntt_table, const Data64* intt_table, Modulus64* modulus,
        const Data64* n_inverse, const Data64* half, const Data64* half_mod,
        const Data64* inverse, int q_size, int p_size, int n_power,
        cudaStream_t stream);

    //////////////////////////////////////////////////////////////////////////////////
    //////////////////////////////////////////////////////////////////////////////////
    //////////////////////////////////////////////////////////////////////////////////

    __global__ void encrypt_lwe_kernel(const int32_t* sk,
                                       const int32_t* output_a,
                                       int32_t* output_b, int n, int k);

} // namespace heongpu

#endif // HEONGPU_ENCRYPTION_H
