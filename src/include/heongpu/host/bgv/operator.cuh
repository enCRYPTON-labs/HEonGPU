// Copyright 2024-2026 Alişah Özcan
// Copyright 2026 enCRYPTON-Labs
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#ifndef HEONGPU_BGV_OPERATOR_H
#define HEONGPU_BGV_OPERATOR_H

#include <heongpu/kernel/addition.cuh>
#include <heongpu/kernel/multiplication.cuh>
#include <heongpu/kernel/switchkey.cuh>
#include <heongpu/kernel/encoding.cuh>

#include <heongpu/host/bgv/context.cuh>
#include <heongpu/host/bgv/encoder.cuh>
#include <heongpu/host/bgv/plaintext.cuh>
#include <heongpu/host/bgv/ciphertext.cuh>

namespace heongpu
{

    /**
     * @brief HEOperator performs the homomorphic operations of BGV on
     * ciphertexts in the NTT domain.
     *
     * Ciphertexts have a level: mod_switch divides a ciphertext by the last
     * prime of its modulus, which reduces the noise, and mod_drop drops the
     * prime without dividing. Operations on two ciphertexts need the same
     * level and throw LevelMismatchError otherwise. Ciphertexts carry a
     * correction factor (see Ciphertext<Scheme::BGV>::correction_factor);
     * additions of ciphertexts with different correction factors multiply
     * them by small constants first.
     */
    template <> class HEOperator<Scheme::BGV>
    {
      protected:
        /**
         * @brief Construct a new HEOperator object with the given parameters.
         *
         * @param context Reference to the Parameters object that sets the
         * encryption parameters for the operator.
         */
        __host__ HEOperator(HEContext<Scheme::BGV> context,
                            HEEncoder<Scheme::BGV>& encoder);

      public:
        /**
         * @brief Adds two ciphertexts of the same level and stores the result
         * in the output.
         *
         * @param input1 First input ciphertext to be added.
         * @param input2 Second input ciphertext to be added.
         * @param output Ciphertext where the result of the addition is stored.
         */
        __host__ void add(const Ciphertext<Scheme::BGV>& input1,
                          const Ciphertext<Scheme::BGV>& input2,
                          Ciphertext<Scheme::BGV>& output,
                          const ExecutionOptions& options = ExecutionOptions());

        /**
         * @brief Adds the second ciphertext to the first ciphertext, modifying
         * the first ciphertext with the result.
         *
         * @param input1 The ciphertext to which the value of input2 will be
         * added.
         * @param input2 The ciphertext to be added to input1.
         */
        __host__ void
        add_inplace(Ciphertext<Scheme::BGV>& input1,
                    const Ciphertext<Scheme::BGV>& input2,
                    const ExecutionOptions& options = ExecutionOptions())
        {
            add(input1, input2, input1, options);
        }

        /**
         * @brief Subtracts the second ciphertext from the first (both of the
         * same level) and stores the result in the output.
         *
         * @param input1 First input ciphertext (minuend).
         * @param input2 Second input ciphertext (subtrahend).
         * @param output Ciphertext where the result of the subtraction is
         * stored.
         */
        __host__ void sub(const Ciphertext<Scheme::BGV>& input1,
                          const Ciphertext<Scheme::BGV>& input2,
                          Ciphertext<Scheme::BGV>& output,
                          const ExecutionOptions& options = ExecutionOptions());

        /**
         * @brief Subtracts the second ciphertext from the first, modifying the
         * first ciphertext with the result.
         *
         * @param input1 The ciphertext from which input2 will be subtracted.
         * @param input2 The ciphertext to subtract from input1.
         */
        __host__ void
        sub_inplace(Ciphertext<Scheme::BGV>& input1,
                    const Ciphertext<Scheme::BGV>& input2,
                    const ExecutionOptions& options = ExecutionOptions())
        {
            sub(input1, input2, input1, options);
        }

        /**
         * @brief Negates a ciphertext and stores the result in the output.
         *
         * @param input1 Input ciphertext to be negated.
         * @param output Ciphertext where the result of the negation is stored.
         */
        __host__ void
        negate(const Ciphertext<Scheme::BGV>& input1,
               Ciphertext<Scheme::BGV>& output,
               const ExecutionOptions& options = ExecutionOptions());

        /**
         * @brief Negates a ciphertext in-place, modifying the input ciphertext.
         *
         * @param input1 Ciphertext to be negated.
         */
        __host__ void
        negate_inplace(Ciphertext<Scheme::BGV>& input1,
                       const ExecutionOptions& options = ExecutionOptions())
        {
            negate(input1, input1, options);
        }

        /**
         * @brief Adds a ciphertext and a plaintext (of the encoder, or in the
         * NTT domain from transform_to_ntt) and stores the result in the
         * output.
         *
         * @param input1 Input ciphertext to be added.
         * @param input2 Input plaintext to be added.
         * @param output Ciphertext where the result of the addition is stored.
         */
        __host__ void
        add_plain(const Ciphertext<Scheme::BGV>& input1,
                  const Plaintext<Scheme::BGV>& input2,
                  Ciphertext<Scheme::BGV>& output,
                  const ExecutionOptions& options = ExecutionOptions());

        /**
         * @brief Adds a plaintext to a ciphertext in-place, modifying the input
         * ciphertext.
         *
         * @param input1 Ciphertext to which the plaintext will be added.
         * @param input2 Plaintext to be added to the ciphertext.
         */
        __host__ void
        add_plain_inplace(Ciphertext<Scheme::BGV>& input1,
                          const Plaintext<Scheme::BGV>& input2,
                          const ExecutionOptions& options = ExecutionOptions())
        {
            add_plain(input1, input2, input1, options);
        }

        /**
         * @brief Subtracts a plaintext from a ciphertext and stores the result
         * in the output.
         *
         * @param input1 Input ciphertext (minuend).
         * @param input2 Input plaintext (subtrahend).
         * @param output Ciphertext where the result of the subtraction is
         * stored.
         */
        __host__ void
        sub_plain(const Ciphertext<Scheme::BGV>& input1,
                  const Plaintext<Scheme::BGV>& input2,
                  Ciphertext<Scheme::BGV>& output,
                  const ExecutionOptions& options = ExecutionOptions());

        /**
         * @brief Subtracts a plaintext from a ciphertext in-place, modifying
         * the input ciphertext.
         *
         * @param input1 Ciphertext from which the plaintext will be subtracted.
         * @param input2 Plaintext to be subtracted from the ciphertext.
         */
        __host__ void
        sub_plain_inplace(Ciphertext<Scheme::BGV>& input1,
                          const Plaintext<Scheme::BGV>& input2,
                          const ExecutionOptions& options = ExecutionOptions())
        {
            sub_plain(input1, input2, input1, options);
        }

        /**
         * @brief Multiplies a ciphertext by a plaintext (of the encoder, or in
         * the NTT domain from transform_to_ntt) and stores the result in the
         * output. The correction factor does not change.
         *
         * @param input1 Input ciphertext to be multiplied.
         * @param input2 Plaintext to be multiplied.
         * @param output Ciphertext where the result of the multiplication is
         * stored.
         */
        __host__ void
        multiply_plain(const Ciphertext<Scheme::BGV>& input1,
                       const Plaintext<Scheme::BGV>& input2,
                       Ciphertext<Scheme::BGV>& output,
                       const ExecutionOptions& options = ExecutionOptions());

        /**
         * @brief Multiplies a plaintext with a ciphertext in-place, modifying
         * the input ciphertext.
         *
         * @param input1 Ciphertext to be multiplied by the plaintext.
         * @param input2 Plaintext to be multiplied.
         */
        __host__ void multiply_plain_inplace(
            Ciphertext<Scheme::BGV>& input1,
            const Plaintext<Scheme::BGV>& input2,
            const ExecutionOptions& options = ExecutionOptions())
        {
            multiply_plain(input1, input2, input1, options);
        }

        /**
         * @brief Switches a ciphertext to the next level: divides it by the
         * last prime q of its modulus, so that the noise is about q times
         * smaller. The correction factor is multiplied by q^-1 mod t.
         *
         * @param input1 Input ciphertext, of two components and not at the
         * lowest level.
         * @param output Ciphertext where the result is stored.
         */
        __host__ void
        mod_switch(const Ciphertext<Scheme::BGV>& input1,
                   Ciphertext<Scheme::BGV>& output,
                   const ExecutionOptions& options = ExecutionOptions());

        /**
         * @brief Switches a ciphertext to the next level in-place; see
         * mod_switch.
         *
         * @param input1 Ciphertext to be switched.
         */
        __host__ void
        mod_switch_inplace(Ciphertext<Scheme::BGV>& input1,
                           const ExecutionOptions& options = ExecutionOptions())
        {
            mod_switch(input1, input1, options);
        }

        /**
         * @brief Drops the last prime of the modulus of a ciphertext without
         * dividing by it: the noise stays the same. Brings operands to the
         * same level.
         *
         * @param input1 Input ciphertext, not at the lowest level.
         * @param output Ciphertext where the result is stored.
         */
        __host__ void
        mod_drop(const Ciphertext<Scheme::BGV>& input1,
                 Ciphertext<Scheme::BGV>& output,
                 const ExecutionOptions& options = ExecutionOptions());

        /**
         * @brief Drops the last prime of the modulus of a ciphertext in-place;
         * see mod_drop.
         *
         * @param input1 Ciphertext whose last prime is dropped.
         */
        __host__ void
        mod_drop_inplace(Ciphertext<Scheme::BGV>& input1,
                         const ExecutionOptions& options = ExecutionOptions())
        {
            mod_drop(input1, input1, options);
        }

        /**
         * @brief Transforms a plaintext of the encoder to the NTT domain,
         * lifted to all primes of Q, which saves the transformation in repeated
         * add_plain, sub_plain and multiply_plain at any level.
         *
         * @param input1 Plaintext of the encoder.
         * @param output Plaintext where the result is stored.
         */
        __host__ void
        transform_to_ntt(const Plaintext<Scheme::BGV>& input1,
                         Plaintext<Scheme::BGV>& output,
                         const ExecutionOptions& options = ExecutionOptions());

        /**
         * @brief Transforms a plaintext to the NTT domain in-place; see
         * transform_to_ntt.
         *
         * @param input1 Plaintext to be transformed.
         */
        __host__ void transform_to_ntt_inplace(
            Plaintext<Scheme::BGV>& input1,
            const ExecutionOptions& options = ExecutionOptions())
        {
            transform_to_ntt(input1, input1, options);
        }

        HEOperator() = default;
        HEOperator(const HEOperator& copy) = default;
        HEOperator(HEOperator&& source) = default;
        HEOperator& operator=(const HEOperator& assign) = default;
        HEOperator& operator=(HEOperator&& assign) = default;

        // Value-returning versions of the functions above. They give the
        // same results.

        /**
         * @brief Returns input1 + input2; see add(input1, input2, output).
         */
        __host__ Ciphertext<Scheme::BGV>
        add(const Ciphertext<Scheme::BGV>& input1,
            const Ciphertext<Scheme::BGV>& input2,
            const ExecutionOptions& options = ExecutionOptions())
        {
            Ciphertext<Scheme::BGV> output(context_, options);
            add(input1, input2, output, options);
            return output;
        }

        /**
         * @brief Returns input1 - input2; see sub(input1, input2, output).
         */
        __host__ Ciphertext<Scheme::BGV>
        sub(const Ciphertext<Scheme::BGV>& input1,
            const Ciphertext<Scheme::BGV>& input2,
            const ExecutionOptions& options = ExecutionOptions())
        {
            Ciphertext<Scheme::BGV> output(context_, options);
            sub(input1, input2, output, options);
            return output;
        }

        /**
         * @brief Returns -input1; see negate(input1, output).
         */
        __host__ Ciphertext<Scheme::BGV>
        negate(const Ciphertext<Scheme::BGV>& input1,
               const ExecutionOptions& options = ExecutionOptions())
        {
            Ciphertext<Scheme::BGV> output(context_, options);
            negate(input1, output, options);
            return output;
        }

        /**
         * @brief Returns the result of add_plain(input1, input2, output).
         */
        __host__ Ciphertext<Scheme::BGV>
        add_plain(const Ciphertext<Scheme::BGV>& input1,
                  const Plaintext<Scheme::BGV>& input2,
                  const ExecutionOptions& options = ExecutionOptions())
        {
            Ciphertext<Scheme::BGV> output(context_, options);
            add_plain(input1, input2, output, options);
            return output;
        }

        /**
         * @brief Returns the result of sub_plain(input1, input2, output).
         */
        __host__ Ciphertext<Scheme::BGV>
        sub_plain(const Ciphertext<Scheme::BGV>& input1,
                  const Plaintext<Scheme::BGV>& input2,
                  const ExecutionOptions& options = ExecutionOptions())
        {
            Ciphertext<Scheme::BGV> output(context_, options);
            sub_plain(input1, input2, output, options);
            return output;
        }

        /**
         * @brief Returns the result of multiply_plain(input1, input2, output).
         */
        __host__ Ciphertext<Scheme::BGV>
        multiply_plain(const Ciphertext<Scheme::BGV>& input1,
                       const Plaintext<Scheme::BGV>& input2,
                       const ExecutionOptions& options = ExecutionOptions())
        {
            Ciphertext<Scheme::BGV> output(context_, options);
            multiply_plain(input1, input2, output, options);
            return output;
        }

        /**
         * @brief Returns input1 at the next level; see mod_switch(input1,
         * output).
         */
        __host__ Ciphertext<Scheme::BGV>
        mod_switch(const Ciphertext<Scheme::BGV>& input1,
                   const ExecutionOptions& options = ExecutionOptions())
        {
            Ciphertext<Scheme::BGV> output(context_, options);
            mod_switch(input1, output, options);
            return output;
        }

        /**
         * @brief Returns input1 without its last prime; see mod_drop(input1,
         * output).
         */
        __host__ Ciphertext<Scheme::BGV>
        mod_drop(const Ciphertext<Scheme::BGV>& input1,
                 const ExecutionOptions& options = ExecutionOptions())
        {
            Ciphertext<Scheme::BGV> output(context_, options);
            mod_drop(input1, output, options);
            return output;
        }

      protected:
        // Correction factor and the factors of the two operands, so that
        // factor1 * correction_factor1 = factor2 * correction_factor2 =
        // correction factor (mod t), with small centered factors.
        struct BalancedFactors
        {
            Data64 correction_factor;
            Data64 factor1;
            Data64 factor2;
        };

        BalancedFactors
        balance_correction_factors(Data64 correction_factor1,
                                   Data64 correction_factor2) const;

        // Addition (or subtraction) of two ciphertexts of the same level.
        __host__ void add_sub(const Ciphertext<Scheme::BGV>& input1,
                              const Ciphertext<Scheme::BGV>& input2,
                              Ciphertext<Scheme::BGV>& output, bool subtract,
                              const ExecutionOptions& options);

        // Addition (or subtraction) of a plaintext.
        __host__ void add_sub_plain(const Ciphertext<Scheme::BGV>& input1,
                                    const Plaintext<Scheme::BGV>& input2,
                                    Ciphertext<Scheme::BGV>& output,
                                    bool subtract,
                                    const ExecutionOptions& options);

        // The plaintext lifted to count primes of Q in the NTT domain: the
        // plaintext itself if it is in the NTT domain, else lifted to
        // storage.
        __host__ const Data64* plain_ntt(const Plaintext<Scheme::BGV>& plain,
                                         DeviceVector<Data64>& storage,
                                         int count, cudaStream_t stream);

        // Offset of the modulus switching tables of a depth.
        int mod_switch_table_location(int depth) const;

        // Checks that the plaintext belongs to the context and is of the
        // encoder or in the NTT domain.
        void validate_plaintext(const Plaintext<Scheme::BGV>& plain) const;

        HEContext<Scheme::BGV> context_;
        std::shared_ptr<DeviceVector<Data64>> encoding_location_;
    };

    /**
     * @brief HEArithmeticOperator performs arithmetic operations on
     * ciphertexts.
     */
    template <>
    class HEArithmeticOperator<Scheme::BGV> : public HEOperator<Scheme::BGV>
    {
      public:
        /**
         * @brief Constructs a new HEArithmeticOperator object.
         *
         * @param context Encryption parameters.
         * @param encoder Encoder for arithmetic operations.
         */
        HEArithmeticOperator(HEContext<Scheme::BGV> context,
                             HEEncoder<Scheme::BGV>& encoder);
    };

} // namespace heongpu
#endif // HEONGPU_BGV_OPERATOR_H
