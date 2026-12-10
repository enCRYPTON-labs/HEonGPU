// Copyright 2024-2026 Alişah Özcan
// Copyright 2026 enCRYPTON-Labs
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#ifndef HEONGPU_BGV_DECRYPTOR_H
#define HEONGPU_BGV_DECRYPTOR_H

#include "gpuntt/ntt_merge/ntt.cuh"
#include <heongpu/kernel/decryption.cuh>
#include <heongpu/host/bgv/context.cuh>
#include <heongpu/host/bgv/secretkey.cuh>
#include <heongpu/host/bgv/plaintext.cuh>
#include <heongpu/host/bgv/ciphertext.cuh>

namespace heongpu
{

    /**
     * @brief HEDecryptor decrypts BGV ciphertexts of any level into
     * plaintexts modulo t, removing the correction factor, and gives the
     * noise budget left in a ciphertext.
     */
    template <> class HEDecryptor<Scheme::BGV>
    {
      public:
        /**
         * @brief Constructs a new HEDecryptor object with specified parameters
         * and secret key.
         *
         * @param context Reference to the Parameters object that sets the
         * encryption parameters.
         * @param secret_key Reference to the Secretkey object used for
         * decryption.
         */
        __host__ HEDecryptor(HEContext<Scheme::BGV> context,
                             const Secretkey<Scheme::BGV>& secret_key);

        /**
         * @brief Decrypts a ciphertext into a plaintext modulo t.
         *
         * @param plaintext Plaintext object where the result of the decryption
         * will be stored.
         * @param ciphertext Ciphertext object to be decrypted.
         */
        __host__ void
        decrypt(Plaintext<Scheme::BGV>& plaintext,
                const Ciphertext<Scheme::BGV>& ciphertext,
                const ExecutionOptions& options = ExecutionOptions())
        {
            ciphertext.validate_context(context_);
            if (ciphertext.relinearization_required())
            {
                throw std::invalid_argument(
                    "Ciphertext has three components! Relinearize it before "
                    "decrypting it.");
            }

            input_storage_manager(
                ciphertext,
                [&](Ciphertext<Scheme::BGV>& ciphertext_)
                {
                    output_storage_manager(
                        plaintext,
                        [&](Plaintext<Scheme::BGV>& plaintext_)
                        {
                            decrypt_bgv(plaintext_, ciphertext_,
                                        options.stream_);

                            plaintext_.plain_size_ = context_->n;
                            plaintext_.scheme_ = context_->scheme_;
                            plaintext_.context_id_ = context_->context_id_;
                            plaintext_.in_ntt_domain_ = false;
                            plaintext_.plaintext_generated_ = true;
                        },
                        options);
                },
                options, false);
        }

        /**
         * @brief Calculates the remainder of the noise budget in a ciphertext.
         *
         * @param ciphertext Ciphertext object for which the remaining noise
         * budget is calculated.
         * @return int The remainder of the noise budget in the ciphertext.
         */
        __host__ int remainder_noise_budget(
            const Ciphertext<Scheme::BGV>& ciphertext,
            const ExecutionOptions& options = ExecutionOptions())
        {
            return noise_budget_calculation(ciphertext, options);
        }

        HEDecryptor() = default;
        HEDecryptor(const HEDecryptor& copy) = default;
        HEDecryptor(HEDecryptor&& source) = default;
        HEDecryptor& operator=(const HEDecryptor& assign) = default;
        HEDecryptor& operator=(HEDecryptor&& assign) = default;

        // Value-returning versions of the functions above. They give the
        // same results.

        /**
         * @brief Returns ciphertext decrypted into a new plaintext; see
         * decrypt(plaintext, ciphertext).
         */
        __host__ Plaintext<Scheme::BGV>
        decrypt(const Ciphertext<Scheme::BGV>& ciphertext,
                const ExecutionOptions& options = ExecutionOptions())
        {
            Plaintext<Scheme::BGV> output(context_, options);
            decrypt(output, ciphertext, options);
            return output;
        }

      private:
        __host__ void decrypt_bgv(Plaintext<Scheme::BGV>& plaintext,
                                  Ciphertext<Scheme::BGV>& ciphertext,
                                  const cudaStream_t stream);

        __host__ int noise_budget_calculation(
            const Ciphertext<Scheme::BGV>& ciphertext,
            const ExecutionOptions& options = ExecutionOptions());

      private:
        HEContext<Scheme::BGV> context_;

        DeviceVector<Data64> secret_key_;
    };

} // namespace heongpu
#endif // HEONGPU_BGV_DECRYPTOR_H
