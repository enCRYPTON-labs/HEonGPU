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
#include <heongpu/host/bgv/evaluationkey.cuh>

namespace heongpu
{

    /**
     * @brief HEKeyGenerator generates the keys of BGV: secret keys, public
     * keys, relinearization, Galois and switch keys. The errors of the keys
     * are multiples of the plaintext modulus t.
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

        /**
         * @brief Generates a relinearization key using a secret key.
         *
         * @param rk Reference to the Relinkey object where the generated
         * relinearization key will be stored.
         * @param sk Reference to the Secretkey object used to generate the
         * relinearization key.
         */
        __host__ void
        generate_relin_key(Relinkey<Scheme::BGV>& rk,
                           const Secretkey<Scheme::BGV>& sk,
                           const ExecutionOptions& options = ExecutionOptions())
        {
            generate_bgv_relin_key(rk, sk, options);
        }

        /**
         * @brief Generates a Galois key using a secret key.
         *
         * @param gk Reference to the Galoiskey object where the generated
         * Galois key will be stored.
         * @param sk Reference to the Secretkey object used to generate the
         * Galois key.
         */
        __host__ void generate_galois_key(
            Galoiskey<Scheme::BGV>& gk, const Secretkey<Scheme::BGV>& sk,
            const ExecutionOptions& options = ExecutionOptions())
        {
            generate_bgv_galois_key(gk, sk, options);
        }

        /**
         * @brief Generates a switch key for key switching between two secret
         * keys.
         *
         * @param swk Reference to the Switchkey object where the generated
         * switch key will be stored.
         * @param new_sk Reference to the new Secretkey object to switch to.
         * @param old_sk Reference to the old Secretkey object to switch from.
         */
        __host__ void generate_switch_key(
            Switchkey<Scheme::BGV>& swk, const Secretkey<Scheme::BGV>& new_sk,
            const Secretkey<Scheme::BGV>& old_sk,
            const ExecutionOptions& options = ExecutionOptions())
        {
            generate_bgv_switch_key(swk, new_sk, old_sk, options);
        }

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

        /**
         * @brief Returns a new Relinkey of sk; see generate_relin_key.
         */
        __host__ Relinkey<Scheme::BGV>
        relin_key(const Secretkey<Scheme::BGV>& sk,
                  const ExecutionOptions& options = ExecutionOptions())
        {
            Relinkey<Scheme::BGV> output(context_);
            generate_relin_key(output, sk, options);
            return output;
        }

        /**
         * @brief Returns a new Galoiskey of sk; see generate_galois_key.
         */
        __host__ Galoiskey<Scheme::BGV>
        galois_key(const Secretkey<Scheme::BGV>& sk,
                   const ExecutionOptions& options = ExecutionOptions())
        {
            Galoiskey<Scheme::BGV> output(context_);
            generate_galois_key(output, sk, options);
            return output;
        }

        /**
         * @brief Returns a new Galoiskey of sk for the given shifts; see
         * generate_galois_key.
         */
        __host__ Galoiskey<Scheme::BGV>
        galois_key(const Secretkey<Scheme::BGV>& sk, std::vector<int>& shifts,
                   const ExecutionOptions& options = ExecutionOptions())
        {
            Galoiskey<Scheme::BGV> output(context_, shifts);
            generate_galois_key(output, sk, options);
            return output;
        }

      private:
        __host__ void generate_bgv_relin_key(Relinkey<Scheme::BGV>& rk,
                                             const Secretkey<Scheme::BGV>& sk,
                                             const ExecutionOptions& options);

        __host__ void generate_bgv_galois_key(Galoiskey<Scheme::BGV>& gk,
                                              const Secretkey<Scheme::BGV>& sk,
                                              const ExecutionOptions& options);

        __host__ void
        generate_bgv_switch_key(Switchkey<Scheme::BGV>& swk,
                                const Secretkey<Scheme::BGV>& new_sk,
                                const Secretkey<Scheme::BGV>& old_sk,
                                const ExecutionOptions& options);

      private:
        HEContext<Scheme::BGV> context_;

        RNGSeed new_seed_;
    };

} // namespace heongpu
#endif // HEONGPU_BGV_KEYGENERATOR_H
