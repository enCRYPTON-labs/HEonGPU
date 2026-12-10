// Copyright 2024-2026 Alişah Özcan
// Copyright 2026 enCRYPTON-Labs
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#include <heongpu/host/bgv/decryptor.cuh>
#include <algorithm>

namespace heongpu
{
    namespace
    {
        // Offset of the tables of a level with count primes for each prime
        // (single) and for each pair of primes (square), see
        // HEContextImpl<Scheme::BGV>::generate.
        void level_offsets(int Q_size, int depth, int& single, int& square)
        {
            single = 0;
            square = 0;
            for (int i = 0; i < depth; i++)
            {
                single += Q_size - i;
                square += (Q_size - i) * (Q_size - i);
            }
        }
    } // namespace

    __host__ HEDecryptor<Scheme::BGV>::HEDecryptor(
        HEContext<Scheme::BGV> context,
        const Secretkey<Scheme::BGV>& secret_key)
    {
        if (!context || !context->context_generated_)
        {
            throw StateError(
                "HEContext is not generated! Create the "
                "context with GenHEContext and call generate() before "
                "using it.");
        }

        context_ = std::move(context);
        secret_key.validate_context(context_);
        if (!secret_key.secret_key_generated_)
            throw StateError("Secretkey is not generated! Call "
                             "HEKeyGenerator::generate_secret_key first.");

        if (secret_key.storage_type_ == storage_type::device)
        {
            secret_key_ = secret_key.device_locations_;
            HEONGPU_CUDA_CHECK(cudaStreamSynchronize(secret_key_.stream()));
        }
        else
        {
            // The key itself stays in host memory.
            secret_key_ = DeviceVector<Data64>(secret_key.host_locations_);
            HEONGPU_CUDA_CHECK(cudaStreamSynchronize(secret_key_.stream()));
        }
    }

    __host__ void
    HEDecryptor<Scheme::BGV>::decrypt_bgv(Plaintext<Scheme::BGV>& plaintext,
                                          Ciphertext<Scheme::BGV>& ciphertext,
                                          const cudaStream_t stream)
    {
        const auto* ctx = context_.get();
        const int n = ctx->n;
        const int depth = ciphertext.depth_;
        const int count = ctx->Q_size - depth;

        int single = 0;
        int square = 0;
        level_offsets(ctx->Q_size, depth, single, square);

        const Data64 factor_inverse = OPERATOR64::modinv(
            ciphertext.correction_factor_, ctx->plain_modulus_);

        DeviceVector<Data64> output_memory(n, stream);
        DeviceVector<Data64> temp_memory(3 * n * count, stream);

        decryption_modt_ntt(
            ciphertext.data(), secret_key_.data(), output_memory.data(),
            temp_memory.data(), ctx->intt_table_->data(), ctx->modulus_->data(),
            ctx->n_inverse_->data(), ctx->Mi_inv_->data() + single,
            ctx->Mi_mod_t_->data() + single, ctx->Q_mod_t_[depth],
            ctx->plain_modulus_, factor_inverse, count, ctx->n_power, stream);

        plaintext.memory_set(std::move(output_memory));
    }

    __host__ int HEDecryptor<Scheme::BGV>::noise_budget_calculation(
        const Ciphertext<Scheme::BGV>& ciphertext,
        const ExecutionOptions& options)
    {
        const auto* ctx = context_.get();
        const int n = ctx->n;
        const int n_power = ctx->n_power;
        const int depth = ciphertext.depth_;
        const int count = ctx->Q_size - depth;

        int single = 0;
        int square = 0;
        level_offsets(ctx->Q_size, depth, single, square);

        HostVector<Data64> max_norm_memory(count);

        input_storage_manager(
            ciphertext,
            [&](Ciphertext<Scheme::BGV>& ciphertext_)
            {
                // The noise is [ct0 + ct1 * s]_{Q_l} = m + t * e.
                DeviceVector<Data64> temp_memory(n * count, options.stream_);
                decryption_phase_intt(
                    ciphertext_.data(), secret_key_.data(), temp_memory.data(),
                    ctx->intt_table_->data(), ctx->modulus_->data(),
                    ctx->n_inverse_->data(), count, n_power, options.stream_);

                compose_kernel<<<dim3((n >> 8), 1, 1), 256, 0,
                                 options.stream_>>>(
                    temp_memory.data(), temp_memory.data(),
                    ctx->modulus_->data(), ctx->Mi_inv_->data() + single,
                    ctx->Mi_->data() + square,
                    ctx->decryption_modulus_->data() + single, count, n_power);
                HEONGPU_CUDA_CHECK(cudaGetLastError());

                find_max_norm_kernel<<<1, 512, sizeof(Data64) * 512,
                                       options.stream_>>>(
                    temp_memory.data(), temp_memory.data(),
                    ctx->upper_half_threshold_->data() + single,
                    ctx->decryption_modulus_->data() + single, count, n_power);
                HEONGPU_CUDA_CHECK(cudaGetLastError());

                HEONGPU_CUDA_CHECK(
                    cudaMemcpyAsync(max_norm_memory.data(), temp_memory.data(),
                                    count * sizeof(Data64),
                                    cudaMemcpyDeviceToHost, options.stream_));
                HEONGPU_CUDA_CHECK(cudaStreamSynchronize(options.stream_));
            },
            options, false);

        const int level_bits = ctx->level_bit_count_[depth];
        bool zero_norm = true;
        for (int i = 0; i < count; i++)
        {
            zero_norm = zero_norm && (max_norm_memory[i] == 0);
        }
        if (zero_norm)
        {
            return level_bits - 1;
        }

        return std::max(0, level_bits -
                               calculate_big_integer_bit_count(
                                   max_norm_memory.data(), count) -
                               1);
    }

} // namespace heongpu
