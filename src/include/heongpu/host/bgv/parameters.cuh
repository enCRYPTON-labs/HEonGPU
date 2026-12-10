// Copyright 2024-2026 Alişah Özcan
// Copyright 2026 enCRYPTON-Labs
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#ifndef HEONGPU_BGV_PARAMETERS_H
#define HEONGPU_BGV_PARAMETERS_H

#include <cstddef>
#include <ostream>
#include <string>
#include <vector>
#include <heongpu/util/util.cuh>
#include <heongpu/host/bgv/context.cuh>

namespace heongpu
{
    /**
     * @brief BGV parameters chosen by HEParams<Scheme::BGV>::generate(): the
     * ring size, the Q and P primes and the plaintext modulus.
     */
    template <> struct HEParameterSet<Scheme::BGV>
    {
        sec_level_type security_level = sec_level_type::sec128;
        std::size_t poly_modulus_degree = 0;
        // Q: the prime of the lowest level first, then one prime per
        // multiplication, which mod_switch drops from the last.
        std::vector<Data64> coeff_modulus;
        // P, used by key switching.
        std::vector<Data64> special_modulus;
        Data64 plain_modulus = 0;

        // The sum of the bit sizes of the Q and P primes, which the context
        // compares with max_bit_count().
        int total_bit_count() const;

        // The largest total bit count security_level allows for
        // poly_modulus_degree; 0 for sec_level_type::none, which has no
        // limit.
        int max_bit_count() const;

        // The number of digits key switching splits Q into: Q has
        // coeff_modulus.size() primes and each digit up to
        // special_modulus.size() of them.
        int digit_count() const;

        /**
         * @brief Sets the ring size, the moduli and the plaintext modulus of
         * context, before its generate(). Throws ParameterError if the
         * security level of context is not security_level.
         */
        void apply(const HEContext<Scheme::BGV>& context) const;

        /**
         * @brief Returns a new context with these parameters, not generated
         * yet.
         */
        HEContext<Scheme::BGV> make_context() const;

        /**
         * @brief Returns a one line description: the ring size, the bit sizes
         * of the primes, the total bit count against the limit, the number of
         * key switching digits and the plaintext modulus.
         */
        std::string to_string() const;
    };

    /**
     * @brief Chooses BGV parameters from what the computation needs: the
     * plaintext modulus, the multiplicative depth and the security level.
     *
     * The model, calibrated against HEDecryptor::remainder_noise_budget,
     * assumes a multiplication with relinearization followed by mod_switch
     * per level: a fresh or switched ciphertext uses about
     * B = log2(t) + log2(N) / 2 + 1 bits of noise and a product about
     * 2 * B + log2(N) / 2 - 1. Q gets one prime of B + log2(N) / 2 + 1 bits
     * per multiplication, which brings the noise of a product back to B when
     * mod_switch drops it, and a prime of B + 10 bits at the lowest level.
     * generate() takes the smallest ring size N whose security limit fits Q
     * and one P prime with a bit more than the largest Q prime. Then it takes
     * as many of these P primes as fit the limit, at most one per Q prime,
     * and of those the fewest that split Q into the same number of key
     * switching digits.
     *
     * @code
     * heongpu::HEParams<heongpu::Scheme::BGV> params;
     * params.plain_modulus_bit_size = 20;
     * params.multiplicative_depth = 4;
     * auto context = params.make_context();
     * context->generate();
     * @endcode
     */
    template <> struct HEParams<Scheme::BGV>
    {
        // Number of multiplications in a row the computation needs, each
        // followed by mod_switch. A multiplication by a plaintext can use as
        // much noise budget as one by a ciphertext, less if the plaintext is
        // small, for example one value in every slot. The sum of all slots
        // of sum_slots and inner_product uses about log2(N) / 2 bits more
        // than the margin of the lowest level has: count it as a
        // multiplication.
        int multiplicative_depth = 1;
        // The plaintext modulus t, a prime 1 (mod 2N) below 2^31, which
        // batching needs; 0 to take the largest such prime of
        // plain_modulus_bit_size bits.
        Data64 plain_modulus = 0;
        // Bit size of the plaintext modulus when plain_modulus is 0; from
        // log2(N) + 2 to 30.
        int plain_modulus_bit_size = 20;
        // sec128, sec192 or sec256; none for no security limit, which needs
        // poly_modulus_degree and takes one P prime per Q prime unless
        // special_modulus_count is given.
        sec_level_type security_level = sec_level_type::sec128;
        // 0 to take the smallest ring size the security level allows.
        std::size_t poly_modulus_degree = 0;
        // Number of P primes, at most the number of Q primes unless
        // security_level is none; 0 to take as many as fit, see above.
        int special_modulus_count = 0;
        // Moduli given instead of the ones generate() chooses: the bit sizes
        // of the Q and P primes, whose primes are generated as
        // HEContextImpl::set_coeff_modulus_bit_sizes does, or the primes
        // themselves, which need poly_modulus_degree. Either bit sizes or
        // primes, with at least one Q and one P modulus; multiplicative_depth
        // and special_modulus_count keep their defaults then. generate() takes
        // the smallest ring size whose security limit fits them, or
        // poly_modulus_degree.
        std::vector<int> coeff_modulus_bit_sizes;
        std::vector<int> special_modulus_bit_sizes;
        std::vector<Data64> coeff_modulus;
        std::vector<Data64> special_modulus;

        /**
         * @brief Returns the parameters. Throws ParameterError if no
         * supported ring size fits them, or the given poly_modulus_degree or
         * special_modulus_count does not; the message gives the largest depth
         * that fits.
         */
        HEParameterSet<Scheme::BGV> generate() const;

        /**
         * @brief Returns a new context with the parameters of generate(), not
         * generated yet.
         */
        HEContext<Scheme::BGV> make_context() const;
    };

    std::ostream& operator<<(std::ostream& os,
                             const HEParameterSet<Scheme::BGV>& parameters);

} // namespace heongpu
#endif // HEONGPU_BGV_PARAMETERS_H
