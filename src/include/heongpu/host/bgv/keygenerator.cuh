// Copyright 2024-2026 Alişah Özcan
// Copyright 2026 enCRYPTON-Labs
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#ifndef HEONGPU_BGV_KEYGENERATOR_H
#define HEONGPU_BGV_KEYGENERATOR_H

#include "gpuntt/ntt_merge/ntt.cuh"
#include <heongpu/kernel/keygeneration.cuh>
#include <heongpu/host/bgv/context.cuh>
#include <heongpu/host/bgv/secretkey.cuh>
#include <heongpu/host/bgv/publickey.cuh>

namespace heongpu
{

    /**
     * @brief HEKeyGenerator generates the keys of BGV: secret keys and public
     * keys. The errors of the keys are multiples of the plaintext modulus t.
     */
    template <> class HEKeyGenerator<Scheme::BGV>
    {
      public:
        /**
         * @brief Constructs a new HEKeyGenerator object with specified
         * parameters.
         *
         * @param context Reference to the Parameters object that sets the
         * encryption parameters.
         */
        __host__ HEKeyGenerator(HEContext<Scheme::BGV> context);

        /**
         * @brief Generates an exact-weight ternary secret key using private
         * CSPRNG output.
         *
         * Legacy seed setters do not control secret-key sampling.
         * @throws std::runtime_error if private random generation fails.
         *
         * @param sk Reference to the Secretkey object where the generated
         * secret key will be stored.
         */
        __host__ void generate_secret_key(
            Secretkey<Scheme::BGV>& sk,
            const ExecutionOptions& options = ExecutionOptions());

        /**
         * @brief Generates a public key using a secret key.
         *
         * @param pk Reference to the Publickey object where the generated
         * public key will be stored.
         * @param sk Reference to the Secretkey object used to generate the
         * public key.
         */
        __host__ void generate_public_key(
            Publickey<Scheme::BGV>& pk, const Secretkey<Scheme::BGV>& sk,
            const ExecutionOptions& options = ExecutionOptions());

        HEKeyGenerator() = delete;
        HEKeyGenerator(const HEKeyGenerator& copy) = delete;
        HEKeyGenerator(HEKeyGenerator&& source) = delete;
        HEKeyGenerator& operator=(const HEKeyGenerator& assign) = delete;
        HEKeyGenerator& operator=(HEKeyGenerator&& assign) = delete;

        // Value-returning versions of the functions above. They give the
        // same results.

        /**
         * @brief Returns a new secret key; see generate_secret_key.
         */
        __host__ Secretkey<Scheme::BGV>
        secret_key(const ExecutionOptions& options = ExecutionOptions())
        {
            Secretkey<Scheme::BGV> output(context_);
            generate_secret_key(output, options);
            return output;
        }

        /**
         * @brief Returns a new Publickey of sk; see generate_public_key.
         */
        __host__ Publickey<Scheme::BGV>
        public_key(const Secretkey<Scheme::BGV>& sk,
                   const ExecutionOptions& options = ExecutionOptions())
        {
            Publickey<Scheme::BGV> output(context_);
            generate_public_key(output, sk, options);
            return output;
        }

      private:
        HEContext<Scheme::BGV> context_;

        RNGSeed new_seed_;
    };

} // namespace heongpu
#endif // HEONGPU_BGV_KEYGENERATOR_H
