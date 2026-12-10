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
#include <heongpu/host/bgv/evaluationkey.cuh>

#include <optional>
#include <vector>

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
         * @brief Switches a ciphertext down to depth with mod_switch. With
         * correction_factor != 0 the result has that correction factor: the
         * ciphertext is first multiplied by a constant, whose noise the
         * first mod_switch removes, so that additions with ciphertexts of
         * this correction factor need no balancing.
         *
         * @param input1 Input ciphertext, of two components and at most at
         * depth.
         * @param output Ciphertext where the result is stored.
         * @param depth Depth of the result.
         * @param correction_factor Correction factor of the result (from 1 to
         * t - 1), or 0 for the one mod_switch gives.
         */
        __host__ void
        mod_switch_to(const Ciphertext<Scheme::BGV>& input1,
                      Ciphertext<Scheme::BGV>& output, int depth,
                      Data64 correction_factor = 0,
                      const ExecutionOptions& options = ExecutionOptions());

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

        /**
         * @brief Multiplies two ciphertexts of the same level and stores the
         * three component result in the output; relinearize it before other
         * operations that need two components. The correction factor is the
         * product of those of the inputs.
         *
         * @param input1 First input ciphertext to be multiplied.
         * @param input2 Second input ciphertext to be multiplied.
         * @param output Ciphertext where the result of the multiplication is
         * stored.
         */
        __host__ void
        multiply(const Ciphertext<Scheme::BGV>& input1,
                 const Ciphertext<Scheme::BGV>& input2,
                 Ciphertext<Scheme::BGV>& output,
                 const ExecutionOptions& options = ExecutionOptions());

        /**
         * @brief Multiplies two ciphertexts in-place, modifying the first
         * ciphertext.
         *
         * @param input1 Ciphertext to be multiplied, and where the result will
         * be stored.
         * @param input2 Second input ciphertext to be multiplied.
         */
        __host__ void
        multiply_inplace(Ciphertext<Scheme::BGV>& input1,
                         const Ciphertext<Scheme::BGV>& input2,
                         const ExecutionOptions& options = ExecutionOptions())
        {
            multiply(input1, input2, input1, options);
        }

        /**
         * @brief Relinearizes a three component ciphertext in-place with the
         * relinearization key.
         *
         * @param input1 Ciphertext to be relinearized.
         * @param relin_key The Relinkey object used for relinearization.
         */
        __host__ void relinearize_inplace(
            Ciphertext<Scheme::BGV>& input1,
            const Relinkey<Scheme::BGV>& relin_key,
            const ExecutionOptions& options = ExecutionOptions());

        /**
         * @brief Multiplies two ciphertexts and relinearizes the product in
         * one pipeline: the same result as multiply followed by
         * relinearize_inplace.
         *
         * @param input1 First input ciphertext to be multiplied.
         * @param input2 Second input ciphertext to be multiplied.
         * @param output Ciphertext where the relinearized product is stored.
         * @param relin_key The Relinkey object used for relinearization.
         */
        __host__ void multiply_relinearize(
            const Ciphertext<Scheme::BGV>& input1,
            const Ciphertext<Scheme::BGV>& input2,
            Ciphertext<Scheme::BGV>& output,
            const Relinkey<Scheme::BGV>& relin_key,
            const ExecutionOptions& options = ExecutionOptions());

        /**
         * @brief multiply_relinearize followed by mod_switch, the usual step
         * of a BGV multiplication.
         *
         * @param input1 First input ciphertext to be multiplied.
         * @param input2 Second input ciphertext to be multiplied.
         * @param output Ciphertext where the result is stored.
         * @param relin_key The Relinkey object used for relinearization.
         */
        __host__ void multiply_relinearize_mod_switch(
            const Ciphertext<Scheme::BGV>& input1,
            const Ciphertext<Scheme::BGV>& input2,
            Ciphertext<Scheme::BGV>& output,
            const Relinkey<Scheme::BGV>& relin_key,
            const ExecutionOptions& options = ExecutionOptions());

        /**
         * @brief Rotates both rows of the slots of a ciphertext by shift and
         * stores the result in the output. Shifts without their own key are
         * composed from the power of two keys.
         *
         * @param input1 Input ciphertext to be rotated.
         * @param output Ciphertext where the result of the rotation is stored.
         * @param galois_key Galois key used for the rotation operation.
         * @param shift Number of positions to shift the rows.
         */
        __host__ void
        rotate_rows(const Ciphertext<Scheme::BGV>& input1,
                    Ciphertext<Scheme::BGV>& output,
                    const Galoiskey<Scheme::BGV>& galois_key, int shift,
                    const ExecutionOptions& options = ExecutionOptions());

        /**
         * @brief Rotates the rows of a ciphertext in-place; see rotate_rows.
         *
         * @param input1 Ciphertext to be rotated.
         * @param galois_key Galois key used for the rotation operation.
         * @param shift Number of positions to shift the rows.
         */
        __host__ void rotate_rows_inplace(
            Ciphertext<Scheme::BGV>& input1,
            const Galoiskey<Scheme::BGV>& galois_key, int shift,
            const ExecutionOptions& options = ExecutionOptions())
        {
            rotate_rows(input1, input1, galois_key, shift, options);
        }

        /**
         * @brief Swaps the two rows of the slots of a ciphertext and stores
         * the result in the output.
         *
         * @param input1 Input ciphertext to be rotated.
         * @param output Ciphertext where the result of the rotation is stored.
         * @param galois_key Galois key used for the rotation operation.
         */
        __host__ void
        rotate_columns(const Ciphertext<Scheme::BGV>& input1,
                       Ciphertext<Scheme::BGV>& output,
                       const Galoiskey<Scheme::BGV>& galois_key,
                       const ExecutionOptions& options = ExecutionOptions());

        /**
         * @brief Applies a Galois automorphism, which galois_key has a key
         * for, to the ciphertext and stores the result in the output.
         *
         * @param input1 Input ciphertext to which the Galois operation will be
         * applied.
         * @param output Ciphertext where the result of the Galois operation is
         * stored.
         * @param galois_key Galois key used for the operation.
         * @param galois_elt The Galois element to apply.
         */
        __host__ void
        apply_galois(const Ciphertext<Scheme::BGV>& input1,
                     Ciphertext<Scheme::BGV>& output,
                     const Galoiskey<Scheme::BGV>& galois_key, int galois_elt,
                     const ExecutionOptions& options = ExecutionOptions());

        /**
         * @brief Applies a Galois automorphism to the ciphertext in-place; see
         * apply_galois.
         *
         * @param input1 Ciphertext to which the Galois operation will be
         * applied.
         * @param galois_key Galois key used for the operation.
         * @param galois_elt The Galois element to apply.
         */
        __host__ void apply_galois_inplace(
            Ciphertext<Scheme::BGV>& input1,
            const Galoiskey<Scheme::BGV>& galois_key, int galois_elt,
            const ExecutionOptions& options = ExecutionOptions())
        {
            apply_galois(input1, input1, galois_key, galois_elt, options);
        }

        /**
         * @brief Switches a ciphertext to the secret key of switch_key and
         * stores the result in the output.
         *
         * @param input1 Input ciphertext to be key-switched.
         * @param output Ciphertext where the result of the key switching is
         * stored.
         * @param switch_key Switch key used for the key switching operation.
         */
        __host__ void
        keyswitch(const Ciphertext<Scheme::BGV>& input1,
                  Ciphertext<Scheme::BGV>& output,
                  const Switchkey<Scheme::BGV>& switch_key,
                  const ExecutionOptions& options = ExecutionOptions());

        /**
         * @brief Multiplies a ciphertext by X^index (index from 0 to 2N - 1)
         * and stores the result in the output. The noise does not grow.
         *
         * @param input1 Input ciphertext.
         * @param output Ciphertext where the result is stored.
         * @param index Exponent of X.
         */
        __host__ void multiply_power_of_X(
            const Ciphertext<Scheme::BGV>& input1,
            Ciphertext<Scheme::BGV>& output, int index,
            const ExecutionOptions& options = ExecutionOptions());

        /**
         * @brief Returns input1 rotated by each of shifts: the same results as
         * rotate_rows(input1, output, galois_key, shift) for each shift. The
         * rotations by shifts that galois_key has a key for share the
         * decomposition of input1 that key switching starts with, which is
         * computed once, so each of them after the first costs less than a
         * rotate_rows. Other shifts are composed from the power of two keys,
         * as rotate_rows does.
         */
        __host__ std::vector<Ciphertext<Scheme::BGV>> rotate_rows_hoisted(
            const Ciphertext<Scheme::BGV>& input1,
            const Galoiskey<Scheme::BGV>& galois_key,
            const std::vector<int>& shifts,
            const ExecutionOptions& options = ExecutionOptions());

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

        /**
         * @brief Returns input1 * input2; see multiply(input1, input2, output).
         */
        __host__ Ciphertext<Scheme::BGV>
        multiply(const Ciphertext<Scheme::BGV>& input1,
                 const Ciphertext<Scheme::BGV>& input2,
                 const ExecutionOptions& options = ExecutionOptions())
        {
            Ciphertext<Scheme::BGV> output(context_, options);
            multiply(input1, input2, output, options);
            return output;
        }

        /**
         * @brief Returns the relinearized input1 * input2; see
         * multiply_relinearize(input1, input2, output, relin_key).
         */
        __host__ Ciphertext<Scheme::BGV> multiply_relinearize(
            const Ciphertext<Scheme::BGV>& input1,
            const Ciphertext<Scheme::BGV>& input2,
            const Relinkey<Scheme::BGV>& relin_key,
            const ExecutionOptions& options = ExecutionOptions())
        {
            Ciphertext<Scheme::BGV> output(context_, options);
            multiply_relinearize(input1, input2, output, relin_key, options);
            return output;
        }

        /**
         * @brief Returns the relinearized input1 * input2 at the next level;
         * see multiply_relinearize_mod_switch(input1, input2, output,
         * relin_key).
         */
        __host__ Ciphertext<Scheme::BGV> multiply_relinearize_mod_switch(
            const Ciphertext<Scheme::BGV>& input1,
            const Ciphertext<Scheme::BGV>& input2,
            const Relinkey<Scheme::BGV>& relin_key,
            const ExecutionOptions& options = ExecutionOptions())
        {
            Ciphertext<Scheme::BGV> output(context_, options);
            multiply_relinearize_mod_switch(input1, input2, output, relin_key,
                                            options);
            return output;
        }

        /**
         * @brief Returns input1 rotated by shift; see rotate_rows(input1,
         * output, galois_key, shift).
         */
        __host__ Ciphertext<Scheme::BGV>
        rotate_rows(const Ciphertext<Scheme::BGV>& input1,
                    const Galoiskey<Scheme::BGV>& galois_key, int shift,
                    const ExecutionOptions& options = ExecutionOptions())
        {
            Ciphertext<Scheme::BGV> output(context_, options);
            rotate_rows(input1, output, galois_key, shift, options);
            return output;
        }

        /**
         * @brief Returns input1 with its rows swapped; see
         * rotate_columns(input1, output, galois_key).
         */
        __host__ Ciphertext<Scheme::BGV>
        rotate_columns(const Ciphertext<Scheme::BGV>& input1,
                       const Galoiskey<Scheme::BGV>& galois_key,
                       const ExecutionOptions& options = ExecutionOptions())
        {
            Ciphertext<Scheme::BGV> output(context_, options);
            rotate_columns(input1, output, galois_key, options);
            return output;
        }

        /**
         * @brief Returns a ciphertext whose slots all hold the sum of the slots
         * of input1, over both rows. Uses log2(row size) rotations by the
         * steps 1, 2, 4, ..., row size / 2 and one column rotation, so
         * galois_key needs a key for each of these steps, as
         * Galoiskey(context, log2(row size) - 1) has.
         */
        __host__ Ciphertext<Scheme::BGV>
        sum_slots(const Ciphertext<Scheme::BGV>& input1,
                  const Galoiskey<Scheme::BGV>& galois_key,
                  const ExecutionOptions& options = ExecutionOptions())
        {
            Ciphertext<Scheme::BGV> result = input1;
            for (int step = 1; step < (context_->n >> 1); step <<= 1)
            {
                Ciphertext<Scheme::BGV> rotated(context_, options);
                rotate_rows(result, rotated, galois_key, step, options);
                add_inplace(result, rotated, options);
            }
            Ciphertext<Scheme::BGV> swapped(context_, options);
            rotate_columns(result, swapped, galois_key, options);
            add_inplace(result, swapped, options);
            return result;
        }

        /**
         * @brief Returns a ciphertext whose slots all hold the inner product
         * of the slots of input1 and input2. Multiplies, relinearizes and then
         * calls sum_slots.
         */
        __host__ Ciphertext<Scheme::BGV>
        inner_product(const Ciphertext<Scheme::BGV>& input1,
                      const Ciphertext<Scheme::BGV>& input2,
                      const Relinkey<Scheme::BGV>& relin_key,
                      const Galoiskey<Scheme::BGV>& galois_key,
                      const ExecutionOptions& options = ExecutionOptions())
        {
            Ciphertext<Scheme::BGV> product(context_, options);
            multiply_relinearize(input1, input2, product, relin_key, options);
            return sum_slots(product, galois_key, options);
        }

        /**
         * @brief Returns a ciphertext whose slots all hold the inner product
         * of the slots of input1 and input2. Multiplies and then calls
         * sum_slots.
         */
        __host__ Ciphertext<Scheme::BGV>
        inner_product(const Ciphertext<Scheme::BGV>& input1,
                      const Plaintext<Scheme::BGV>& input2,
                      const Galoiskey<Scheme::BGV>& galois_key,
                      const ExecutionOptions& options = ExecutionOptions())
        {
            Ciphertext<Scheme::BGV> product(context_, options);
            multiply_plain(input1, input2, product, options);
            return sum_slots(product, galois_key, options);
        }

      protected:
        // The ModUp of key switching at depth: splits c1 (coefficient form)
        // into the digits of the level and extends them to P * Q_l (only
        // the first NTT stage without last_stage).
        __host__ void decompose_ntt_bgv(const Data64* c1, Data64* digits,
                                        int depth, bool last_stage,
                                        cudaStream_t stream);

        // Products of the digits with the key, summed (2 x (Q_l + P) limbs).
        __host__ void multiply_accumulate_bgv(const Data64* digits,
                                              bool digits_complete,
                                              const Data64* key, Data64* output,
                                              int depth, cudaStream_t stream);

        // ModDown of BGV of the key switched accumulator at depth, plus ct
        // (with ct2 the product ct * ct2) for the first ct_components
        // components; see divide_round_lastq_ntt.
        __host__ void mod_down_bgv(const Data64* accumulator, const Data64* ct,
                                   const Data64* ct2, Data64* output, int depth,
                                   int ct_components, int galois_elt_inverse,
                                   cudaStream_t stream);

        // The digits of c1 of a ciphertext in P * Q_l, NTT form: the part of
        // a Galois automorphism that automorphisms of one ciphertext share.
        struct GaloisDecomposition
        {
            /// Digits of c1 in the NTT domain, or after the first NTT stage.
            DeviceVector<Data64> digits;
            /// The digits are in the NTT domain.
            bool complete;
        };

        __host__ GaloisDecomposition
        decompose_for_galois(const Ciphertext<Scheme::BGV>& input1,
                             cudaStream_t stream, bool complete = true);

        // Applies the automorphism of galois_elt (galois_elt_zero for the
        // column rotation) to input1, given its decomposition.
        __host__ void
        apply_galois_decomposed(const Ciphertext<Scheme::BGV>& input1,
                                GaloisDecomposition& decomposition,
                                Ciphertext<Scheme::BGV>& output,
                                const Galoiskey<Scheme::BGV>& galois_key,
                                int galois_elt, cudaStream_t stream);

        // Whether galois_key has a key for galois_elt.
        bool has_galois_key(const Galoiskey<Scheme::BGV>& galois_key,
                            int galois_elt) const;

        // Checks a two component ciphertext of the context for rotations and
        // key switching.
        void
        validate_rotation_input(const Ciphertext<Scheme::BGV>& input1) const;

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

    /**
     * @brief HELogicOperator performs logic gates on the bits, 0 or 1, in the
     * slots of BGV ciphertexts, with the arithmetic of HEOperator: NOT(a) =
     * 1 - a, AND(a, b) = a b, OR(a, b) = a + b - a b, XOR(a, b) =
     * a + b - 2 a b, and NAND, NOR and XNOR are their NOT. The operands need
     * the same level; a gate of two ciphertexts uses one multiplication,
     * after which mod_switch brings the noise down.
     */
    template <>
    class HELogicOperator<Scheme::BGV> : private HEOperator<Scheme::BGV>
    {
      public:
        /**
         * @brief Constructs a new HELogicOperator object.
         *
         * @param context Encryption parameters.
         * @param encoder Encoder for homomorphic operations.
         */
        HELogicOperator(HEContext<Scheme::BGV> context,
                        HEEncoder<Scheme::BGV>& encoder);

        /**
         * @brief Performs logical NOT on ciphertext.
         *
         * @param input1 Input ciphertext.
         * @param output Output ciphertext.
         */
        __host__ void NOT(const Ciphertext<Scheme::BGV>& input1,
                          Ciphertext<Scheme::BGV>& output,
                          const ExecutionOptions& options = ExecutionOptions());

        /**
         * @brief Performs in-place logical NOT on ciphertext.
         *
         * @param input1 Ciphertext updated with result.
         */
        __host__ void
        NOT_inplace(Ciphertext<Scheme::BGV>& input1,
                    const ExecutionOptions& options = ExecutionOptions())
        {
            NOT(input1, input1, options);
        }

        /**
         * @brief Performs logical AND on two ciphertexts: a * b.
         *
         * @param input1 First input ciphertext.
         * @param input2 Second input ciphertext.
         * @param output Output ciphertext.
         * @param relin_key Relinearization key.
         */
        __host__ void AND(const Ciphertext<Scheme::BGV>& input1,
                          const Ciphertext<Scheme::BGV>& input2,
                          Ciphertext<Scheme::BGV>& output,
                          const Relinkey<Scheme::BGV>& relin_key,
                          const ExecutionOptions& options = ExecutionOptions());

        /**
         * @brief Performs in-place logical AND on two ciphertexts.
         *
         * @param input1 Ciphertext updated with result.
         * @param input2 Second input ciphertext.
         * @param relin_key Relinearization key.
         */
        __host__ void
        AND_inplace(Ciphertext<Scheme::BGV>& input1,
                    const Ciphertext<Scheme::BGV>& input2,
                    const Relinkey<Scheme::BGV>& relin_key,
                    const ExecutionOptions& options = ExecutionOptions())
        {
            AND(input1, input2, input1, relin_key, options);
        }

        /**
         * @brief Performs logical AND on a ciphertext and a plaintext.
         *
         * @param input1 Input ciphertext.
         * @param input2 Input plaintext.
         * @param output Output ciphertext.
         */
        __host__ void AND(const Ciphertext<Scheme::BGV>& input1,
                          const Plaintext<Scheme::BGV>& input2,
                          Ciphertext<Scheme::BGV>& output,
                          const ExecutionOptions& options = ExecutionOptions());

        /**
         * @brief Performs in-place logical AND on a ciphertext and a
         * plaintext.
         *
         * @param input1 Ciphertext updated with result.
         * @param input2 Input plaintext.
         */
        __host__ void
        AND_inplace(Ciphertext<Scheme::BGV>& input1,
                    const Plaintext<Scheme::BGV>& input2,
                    const ExecutionOptions& options = ExecutionOptions())
        {
            AND(input1, input2, input1, options);
        }

        /**
         * @brief Performs logical OR on two ciphertexts: a + b - a * b.
         *
         * @param input1 First input ciphertext.
         * @param input2 Second input ciphertext.
         * @param output Output ciphertext.
         * @param relin_key Relinearization key.
         */
        __host__ void OR(const Ciphertext<Scheme::BGV>& input1,
                         const Ciphertext<Scheme::BGV>& input2,
                         Ciphertext<Scheme::BGV>& output,
                         const Relinkey<Scheme::BGV>& relin_key,
                         const ExecutionOptions& options = ExecutionOptions());

        /**
         * @brief Performs in-place logical OR on two ciphertexts.
         *
         * @param input1 Ciphertext updated with result.
         * @param input2 Second input ciphertext.
         * @param relin_key Relinearization key.
         */
        __host__ void
        OR_inplace(Ciphertext<Scheme::BGV>& input1,
                   const Ciphertext<Scheme::BGV>& input2,
                   const Relinkey<Scheme::BGV>& relin_key,
                   const ExecutionOptions& options = ExecutionOptions())
        {
            OR(input1, input2, input1, relin_key, options);
        }

        /**
         * @brief Performs logical OR on a ciphertext and a plaintext.
         *
         * @param input1 Input ciphertext.
         * @param input2 Input plaintext.
         * @param output Output ciphertext.
         */
        __host__ void OR(const Ciphertext<Scheme::BGV>& input1,
                         const Plaintext<Scheme::BGV>& input2,
                         Ciphertext<Scheme::BGV>& output,
                         const ExecutionOptions& options = ExecutionOptions());

        /**
         * @brief Performs in-place logical OR on a ciphertext and a
         * plaintext.
         *
         * @param input1 Ciphertext updated with result.
         * @param input2 Input plaintext.
         */
        __host__ void
        OR_inplace(Ciphertext<Scheme::BGV>& input1,
                   const Plaintext<Scheme::BGV>& input2,
                   const ExecutionOptions& options = ExecutionOptions())
        {
            OR(input1, input2, input1, options);
        }

        /**
         * @brief Performs logical XOR on two ciphertexts: a + b - 2 * a * b.
         *
         * @param input1 First input ciphertext.
         * @param input2 Second input ciphertext.
         * @param output Output ciphertext.
         * @param relin_key Relinearization key.
         */
        __host__ void XOR(const Ciphertext<Scheme::BGV>& input1,
                          const Ciphertext<Scheme::BGV>& input2,
                          Ciphertext<Scheme::BGV>& output,
                          const Relinkey<Scheme::BGV>& relin_key,
                          const ExecutionOptions& options = ExecutionOptions());

        /**
         * @brief Performs in-place logical XOR on two ciphertexts.
         *
         * @param input1 Ciphertext updated with result.
         * @param input2 Second input ciphertext.
         * @param relin_key Relinearization key.
         */
        __host__ void
        XOR_inplace(Ciphertext<Scheme::BGV>& input1,
                    const Ciphertext<Scheme::BGV>& input2,
                    const Relinkey<Scheme::BGV>& relin_key,
                    const ExecutionOptions& options = ExecutionOptions())
        {
            XOR(input1, input2, input1, relin_key, options);
        }

        /**
         * @brief Performs logical XOR on a ciphertext and a plaintext.
         *
         * @param input1 Input ciphertext.
         * @param input2 Input plaintext.
         * @param output Output ciphertext.
         */
        __host__ void XOR(const Ciphertext<Scheme::BGV>& input1,
                          const Plaintext<Scheme::BGV>& input2,
                          Ciphertext<Scheme::BGV>& output,
                          const ExecutionOptions& options = ExecutionOptions());

        /**
         * @brief Performs in-place logical XOR on a ciphertext and a
         * plaintext.
         *
         * @param input1 Ciphertext updated with result.
         * @param input2 Input plaintext.
         */
        __host__ void
        XOR_inplace(Ciphertext<Scheme::BGV>& input1,
                    const Plaintext<Scheme::BGV>& input2,
                    const ExecutionOptions& options = ExecutionOptions())
        {
            XOR(input1, input2, input1, options);
        }

        /**
         * @brief Performs logical NAND on two ciphertexts: 1 - a * b.
         *
         * @param input1 First input ciphertext.
         * @param input2 Second input ciphertext.
         * @param output Output ciphertext.
         * @param relin_key Relinearization key.
         */
        __host__ void
        NAND(const Ciphertext<Scheme::BGV>& input1,
             const Ciphertext<Scheme::BGV>& input2,
             Ciphertext<Scheme::BGV>& output,
             const Relinkey<Scheme::BGV>& relin_key,
             const ExecutionOptions& options = ExecutionOptions());

        /**
         * @brief Performs in-place logical NAND on two ciphertexts.
         *
         * @param input1 Ciphertext updated with result.
         * @param input2 Second input ciphertext.
         * @param relin_key Relinearization key.
         */
        __host__ void
        NAND_inplace(Ciphertext<Scheme::BGV>& input1,
                     const Ciphertext<Scheme::BGV>& input2,
                     const Relinkey<Scheme::BGV>& relin_key,
                     const ExecutionOptions& options = ExecutionOptions())
        {
            NAND(input1, input2, input1, relin_key, options);
        }

        /**
         * @brief Performs logical NAND on a ciphertext and a plaintext.
         *
         * @param input1 Input ciphertext.
         * @param input2 Input plaintext.
         * @param output Output ciphertext.
         */
        __host__ void
        NAND(const Ciphertext<Scheme::BGV>& input1,
             const Plaintext<Scheme::BGV>& input2,
             Ciphertext<Scheme::BGV>& output,
             const ExecutionOptions& options = ExecutionOptions());

        /**
         * @brief Performs in-place logical NAND on a ciphertext and a
         * plaintext.
         *
         * @param input1 Ciphertext updated with result.
         * @param input2 Input plaintext.
         */
        __host__ void
        NAND_inplace(Ciphertext<Scheme::BGV>& input1,
                     const Plaintext<Scheme::BGV>& input2,
                     const ExecutionOptions& options = ExecutionOptions())
        {
            NAND(input1, input2, input1, options);
        }

        /**
         * @brief Performs logical NOR on two ciphertexts: 1 - (a + b - a * b).
         *
         * @param input1 First input ciphertext.
         * @param input2 Second input ciphertext.
         * @param output Output ciphertext.
         * @param relin_key Relinearization key.
         */
        __host__ void NOR(const Ciphertext<Scheme::BGV>& input1,
                          const Ciphertext<Scheme::BGV>& input2,
                          Ciphertext<Scheme::BGV>& output,
                          const Relinkey<Scheme::BGV>& relin_key,
                          const ExecutionOptions& options = ExecutionOptions());

        /**
         * @brief Performs in-place logical NOR on two ciphertexts.
         *
         * @param input1 Ciphertext updated with result.
         * @param input2 Second input ciphertext.
         * @param relin_key Relinearization key.
         */
        __host__ void
        NOR_inplace(Ciphertext<Scheme::BGV>& input1,
                    const Ciphertext<Scheme::BGV>& input2,
                    const Relinkey<Scheme::BGV>& relin_key,
                    const ExecutionOptions& options = ExecutionOptions())
        {
            NOR(input1, input2, input1, relin_key, options);
        }

        /**
         * @brief Performs logical NOR on a ciphertext and a plaintext.
         *
         * @param input1 Input ciphertext.
         * @param input2 Input plaintext.
         * @param output Output ciphertext.
         */
        __host__ void NOR(const Ciphertext<Scheme::BGV>& input1,
                          const Plaintext<Scheme::BGV>& input2,
                          Ciphertext<Scheme::BGV>& output,
                          const ExecutionOptions& options = ExecutionOptions());

        /**
         * @brief Performs in-place logical NOR on a ciphertext and a
         * plaintext.
         *
         * @param input1 Ciphertext updated with result.
         * @param input2 Input plaintext.
         */
        __host__ void
        NOR_inplace(Ciphertext<Scheme::BGV>& input1,
                    const Plaintext<Scheme::BGV>& input2,
                    const ExecutionOptions& options = ExecutionOptions())
        {
            NOR(input1, input2, input1, options);
        }

        /**
         * @brief Performs logical XNOR on two ciphertexts: 1 - (a + b - 2 * a *
         * b).
         *
         * @param input1 First input ciphertext.
         * @param input2 Second input ciphertext.
         * @param output Output ciphertext.
         * @param relin_key Relinearization key.
         */
        __host__ void
        XNOR(const Ciphertext<Scheme::BGV>& input1,
             const Ciphertext<Scheme::BGV>& input2,
             Ciphertext<Scheme::BGV>& output,
             const Relinkey<Scheme::BGV>& relin_key,
             const ExecutionOptions& options = ExecutionOptions());

        /**
         * @brief Performs in-place logical XNOR on two ciphertexts.
         *
         * @param input1 Ciphertext updated with result.
         * @param input2 Second input ciphertext.
         * @param relin_key Relinearization key.
         */
        __host__ void
        XNOR_inplace(Ciphertext<Scheme::BGV>& input1,
                     const Ciphertext<Scheme::BGV>& input2,
                     const Relinkey<Scheme::BGV>& relin_key,
                     const ExecutionOptions& options = ExecutionOptions())
        {
            XNOR(input1, input2, input1, relin_key, options);
        }

        /**
         * @brief Performs logical XNOR on a ciphertext and a plaintext.
         *
         * @param input1 Input ciphertext.
         * @param input2 Input plaintext.
         * @param output Output ciphertext.
         */
        __host__ void
        XNOR(const Ciphertext<Scheme::BGV>& input1,
             const Plaintext<Scheme::BGV>& input2,
             Ciphertext<Scheme::BGV>& output,
             const ExecutionOptions& options = ExecutionOptions());

        /**
         * @brief Performs in-place logical XNOR on a ciphertext and a
         * plaintext.
         *
         * @param input1 Ciphertext updated with result.
         * @param input2 Input plaintext.
         */
        __host__ void
        XNOR_inplace(Ciphertext<Scheme::BGV>& input1,
                     const Plaintext<Scheme::BGV>& input2,
                     const ExecutionOptions& options = ExecutionOptions())
        {
            XNOR(input1, input2, input1, options);
        }

      private:
        // The gate of two ciphertexts or of a ciphertext and a plaintext
        // from the product and the sum of its inputs.
        enum class gate
        {
            and_gate,
            or_gate,
            xor_gate,
            nand_gate,
            nor_gate,
            xnor_gate
        };

        __host__ void apply_gate(gate type,
                                 const Ciphertext<Scheme::BGV>& input1,
                                 const Ciphertext<Scheme::BGV>* input2,
                                 const Plaintext<Scheme::BGV>* plain,
                                 Ciphertext<Scheme::BGV>& output,
                                 const Relinkey<Scheme::BGV>* relin_key,
                                 const ExecutionOptions& options);

        // The plaintext with 1 in every slot, in the NTT domain.
        Plaintext<Scheme::BGV> one_;
    };

} // namespace heongpu
#endif // HEONGPU_BGV_OPERATOR_H
