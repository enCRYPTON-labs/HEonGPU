// Copyright 2024-2026 Alişah Özcan
// Copyright 2026 enCRYPTON-Labs
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#ifndef HEONGPU_BGV_ENCRYPTOR_H
#define HEONGPU_BGV_ENCRYPTOR_H

#include "gpuntt/ntt_merge/ntt.cuh"
#include <heongpu/kernel/encoding.cuh>
#include <heongpu/kernel/encryption.cuh>
#include <heongpu/host/bgv/context.cuh>
#include <heongpu/host/bgv/publickey.cuh>
#include <heongpu/host/bgv/plaintext.cuh>
#include <heongpu/host/bgv/ciphertext.cuh>

namespace heongpu
{

    /**
     * @brief HEEncryptor is responsible for encrypting plaintexts into
     * ciphertexts using public keys in homomorphic encryption schemes.
     *
     * For BGV it encrypts plaintexts into ciphertexts at the top level, in the
     * NTT domain and with correction factor 1.
     */
    template <> class HEEncryptor<Scheme::BGV>
    {
      public:
        /**
         * @brief Constructs a new HEEncryptor object with specified parameters
         * and public key.
         *
         * @param context Reference to the Parameters object that sets the
         * encryption parameters.
         * @param public_key Reference to the Publickey object used for
         * encryption.
         */
        __host__ HEEncryptor(HEContext<Scheme::BGV> context,
                             const Publickey<Scheme::BGV>& public_key);

        /**
         * @brief Encrypts a plaintext into a ciphertext.
         *
         * @param ciphertext Ciphertext object where the result of the
         * encryption will be stored.
         * @param plaintext Plaintext object to be encrypted.
         */
        __host__ void
        encrypt(Ciphertext<Scheme::BGV>& ciphertext,
                const Plaintext<Scheme::BGV>& plaintext,
                const ExecutionOptions& options = ExecutionOptions())
        {
            plaintext.validate_context(context_);

            if (plaintext.size() < context_->n || plaintext.in_ntt_domain())
            {
                throw std::invalid_argument(
                    "Invalid plaintext! Expected a plaintext of the encoder.");
            }

            input_storage_manager(
                plaintext,
                [&](Plaintext<Scheme::BGV>& plaintext_)
                {
                    output_storage_manager(
                        ciphertext,
                        [&](Ciphertext<Scheme::BGV>& ciphertext_)
                        {
                            encrypt_bgv(ciphertext_, plaintext_,
                                        options.stream_);

                            ciphertext_.scheme_ = context_->scheme_;
                            ciphertext_.context_id_ = context_->context_id_;
                            ciphertext_.ring_size_ = context_->n;
                            ciphertext_.coeff_modulus_count_ = context_->Q_size;
                            ciphertext_.cipher_size_ = 2;
                            ciphertext_.depth_ = 0;
                            ciphertext_.in_ntt_domain_ = true;
                            ciphertext_.correction_factor_ = 1;
                            ciphertext_.relinearization_required_ = false;
                            ciphertext_.ciphertext_generated_ = true;
                        },
                        options);
                },
                options, false);
        }

        HEEncryptor() = default;
        HEEncryptor(const HEEncryptor& copy) = default;
        HEEncryptor(HEEncryptor&& source) = default;
        HEEncryptor& operator=(const HEEncryptor& assign) = default;
        HEEncryptor& operator=(HEEncryptor&& assign) = default;

        // Value-returning versions of the functions above. They give the
        // same results.

        /**
         * @brief Returns plaintext encrypted into a new ciphertext; see
         * encrypt(ciphertext, plaintext).
         */
        __host__ Ciphertext<Scheme::BGV>
        encrypt(const Plaintext<Scheme::BGV>& plaintext,
                const ExecutionOptions& options = ExecutionOptions())
        {
            Ciphertext<Scheme::BGV> output(context_, options);
            encrypt(output, plaintext, options);
            return output;
        }

      private:
        __host__ void encrypt_bgv(Ciphertext<Scheme::BGV>& ciphertext,
                                  Plaintext<Scheme::BGV>& plaintext,
                                  const cudaStream_t stream);

      private:
        HEContext<Scheme::BGV> context_;

        DeviceVector<Data64> public_key_;
    };

} // namespace heongpu
#endif // HEONGPU_BGV_ENCRYPTOR_H
