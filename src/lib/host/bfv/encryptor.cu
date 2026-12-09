// Copyright 2024-2026 Alişah Özcan
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#include <heongpu/host/bfv/encryptor.cuh>

namespace heongpu
{
    __host__ HEEncryptor<Scheme::BFV>::HEEncryptor(
        HEContext<Scheme::BFV> context,
        const Publickey<Scheme::BFV>& public_key)
    {
        if (!context || !context->context_generated_)
        {
            throw StateError(
                "HEContext is not generated! Create the "
                "context with GenHEContext and call generate() before "
                "using it.");
        }

        context_ = std::move(context);
        public_key.validate_context(context_);

        if (public_key.storage_type_ == storage_type::device)
        {
            public_key_ = public_key.device_locations_;
        }
        else
        {
            // The key itself stays in host memory.
            public_key_ = DeviceVector<Data64>(public_key.host_locations_);
            HEONGPU_CUDA_CHECK(cudaStreamSynchronize(public_key_.stream()));
        }

        // context_ holds all parameters
    }

    __host__ void
    HEEncryptor<Scheme::BFV>::encrypt_bfv(Ciphertext<Scheme::BFV>& ciphertext,
                                          Plaintext<Scheme::BFV>& plaintext,
                                          const cudaStream_t stream)
    {
        const auto* ctx = context_.get();
        const int n = ctx->n;
        const int n_power = ctx->n_power;
        const int Q_prime_size = ctx->Q_prime_size;
        const int Q_size = ctx->Q_size;
        const int P_size = ctx->P_size;

        DeviceVector<Data64> output_memory((2 * n * Q_size), stream);

        DeviceVector<Data64> gpu_space(3 * Q_prime_size * n, stream);
        Data64* u_poly = gpu_space.data();
        Data64* error_poly = u_poly + (Q_prime_size * n);

        RandomNumberGenerator::instance()
            .modular_ternary_random_number_generation(
                u_poly, ctx->modulus_->data(), n_power, Q_prime_size, 1,
                stream);

        RandomNumberGenerator::instance()
            .modular_gaussian_random_number_generation(
                error_std_dev, error_poly, ctx->modulus_->data(), n_power,
                Q_prime_size, 2, stream);

        BFVScaledPlaintext plain;
        plain.message = plaintext.data();
        plain.coeffdiv_plain = ctx->coeeff_div_plainmod_->data();
        plain.plain_modulus = ctx->plain_modulus_;
        plain.Q_mod_t = ctx->Q_mod_t_;
        plain.upper_threshold = ctx->upper_threshold_;

        DeviceVector<Data64> temp(2 * n * (Q_prime_size + P_size), stream);
        public_key_encryption_intt(
            u_poly, error_poly, public_key_.data(), plain, output_memory.data(),
            temp.data(), ctx->ntt_table_->data(), ctx->intt_table_->data(),
            ctx->modulus_->data(), ctx->n_inverse_->data(),
            ctx->half_p_->data(), ctx->half_mod_->data(),
            ctx->last_q_modinv_->data(), Q_size, P_size, n_power, stream);

        ciphertext.memory_set(std::move(output_memory));
    }

} // namespace heongpu
