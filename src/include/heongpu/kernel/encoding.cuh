// Copyright 2024-2026 Alişah Özcan
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#ifndef HEONGPU_ENCODING_H
#define HEONGPU_ENCODING_H

#include <curand_kernel.h>
#include "gpuntt/common/modular_arith.cuh"
#include "gpufft/complex.cuh"
#include <heongpu/util/bigintegerarith.cuh>

namespace heongpu
{

    __global__ void encode_kernel_bfv(Data64* message_encoded, Data64* message,
                                      Data64* location_info,
                                      Modulus64* plain_mod, int message_size);

    __global__ void decode_kernel_bfv(Data64* message, Data64* message_encoded,
                                      Data64* location_info);

    __global__ void encode_kernel_double_ckks_conversion(
        Data64* plaintext, double message, Modulus64* modulus,
        int coeff_modulus_count, double two_pow_64, int n_power);

    __global__ void encode_kernel_coeff_ckks_conversion(
        Data64* plaintext, double* message, Modulus64* modulus,
        int coeff_modulus_count, double two_pow_64, double scale, int n_power);

    /**
     * @brief The BGV plaintext m * factor (m modulo t, coefficient form) to
     * count limbs in the NTT domain, lifted to the centered values in
     * (-t/2, t/2].
     */
    void plain_lift_ntt(const Data64* message, Data64 factor, Data64* output,
                        const Data64* ntt_table, Modulus64* modulus,
                        Modulus64 plain_modulus, int count, int n_power,
                        cudaStream_t stream);

    /**
     * @brief CKKS encoding of message (N/2 slots after the special IFFT) to
     * count limbs in the NTT domain.
     */
    void encode_ckks_ntt(const Complex64* message, Data64* output,
                         const Data64* ntt_table, Modulus64* modulus, int count,
                         int n_power, cudaStream_t stream);

    // Sets every element of output to value.
    __global__ void fill_complex_kernel(Complex64* output, Complex64 value);

    __global__ void double_to_complex_kernel(double* input, Complex64* output);

    __global__ void complex_to_double_kernel(Complex64* input, double* output);

    __global__ void encode_kernel_compose(
        Complex64* complex_message, Data64* plaintext, Modulus64* modulus,
        Data64* Mi_inv, Data64* Mi, Data64* upper_half_threshold,
        Data64* decryption_modulus, int coeff_modulus_count, double scale,
        double two_pow_64, int* reverse_order, int n_power);

    __global__ void decode_kernel_coeff_ckks_compose(
        double* message, Data64* plaintext, Modulus64* modulus, Data64* Mi_inv,
        Data64* Mi, Data64* upper_half_threshold, Data64* decryption_modulus,
        int coeff_modulus_count, double scale, double two_pow_64, int n_power);

} // namespace heongpu
#endif // HEONGPU_ENCODING_H
