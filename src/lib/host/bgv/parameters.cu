// Copyright 2024-2026 Alişah Özcan
// Copyright 2026 enCRYPTON-Labs
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#include <heongpu/host/bgv/parameters.cuh>
#include <algorithm>
#include <climits>
#include <cmath>
#include <sstream>

namespace heongpu
{
    namespace
    {
        constexpr int max_plain_modulus_bit_size = 30;
        // Bits of the prime of the lowest level above the noise.
        constexpr int noise_margin = 10;

        int bit_length(Data64 value)
        {
            return 64 - __builtin_clzll(value);
        }

        int bit_count(const std::vector<Data64>& primes)
        {
            int count = 0;
            for (Data64 prime : primes)
            {
                count += bit_length(prime);
            }
            return count;
        }

        // The noise model, calibrated against remainder_noise_budget for N
        // from 2^12 to 2^16 and plaintext moduli of 17 to 30 bits: a fresh
        // ciphertext and a ciphertext after mod_switch use up to
        // log2(t) + ceil(log2(N) / 2) + 1 bits of noise, a multiplication
        // with relinearization of two of them up to twice that plus
        // ceil(log2(N) / 2) - 1.
        int noise_floor(std::size_t degree, Data64 plain_modulus)
        {
            int log_t =
                static_cast<int>(std::ceil(std::log2(double(plain_modulus))));
            int log_n = calculate_bit_size(degree) - 1;
            return log_t + (log_n + 1) / 2 + 1;
        }

        // The bit sizes of Q: the prime of the lowest level, which keeps the
        // noise margin, then one prime per multiplication, which brings the
        // noise of a product back to the floor.
        std::vector<int> q_bit_sizes(std::size_t degree, Data64 plain_modulus,
                                     int depth)
        {
            int floor = noise_floor(degree, plain_modulus);
            int log_n = calculate_bit_size(degree) - 1;
            int lowest =
                std::max(floor + noise_margin, MIN_USER_DEFINED_MOD_BIT_COUNT);
            int level = std::max(floor + (log_n + 1) / 2 + 1,
                                 MIN_USER_DEFINED_MOD_BIT_COUNT);
            std::vector<int> sizes(
                depth + 1, std::min(level, MAX_USER_DEFINED_MOD_BIT_COUNT));
            sizes[0] = std::min(lowest, MAX_USER_DEFINED_MOD_BIT_COUNT);
            return sizes;
        }

        // Key switching splits Q into digits of as many primes as P has, so
        // P primes with a bit more than the largest Q prime suffice.
        int special_bit_size(const std::vector<int>& q_sizes)
        {
            return std::min(*std::max_element(q_sizes.begin(), q_sizes.end()) +
                                1,
                            MAX_USER_DEFINED_MOD_BIT_COUNT);
        }

        // As many P primes as fit limit next to Q, at most one per Q prime,
        // then the fewest that split Q into the same number of digits: more
        // would make the keys larger without making key switching faster.
        int fitting_special_count(const std::vector<int>& q_sizes, int limit)
        {
            int q_count = static_cast<int>(q_sizes.size());
            int q_bits = 0;
            for (int size : q_sizes)
            {
                q_bits += size;
            }
            int count =
                std::min((limit - q_bits) / special_bit_size(q_sizes), q_count);
            int digits = (q_count + count - 1) / count;
            return (q_count + digits - 1) / digits;
        }

        // Bit count of Q and special_count P primes.
        int total_bit_count_for(std::size_t degree, Data64 plain_modulus,
                                int depth, int special_count)
        {
            std::vector<int> sizes = q_bit_sizes(degree, plain_modulus, depth);
            int count = 0;
            for (int size : sizes)
            {
                count += size;
            }
            return count + special_count * special_bit_size(sizes);
        }

        // The largest total bit count level allows for degree; no limit for
        // sec_level_type::none.
        int bit_limit(sec_level_type level, std::size_t degree)
        {
            return (level == sec_level_type::none)
                       ? INT_MAX
                       : max_coeff_bit_count(level, degree);
        }

        bool supported_degree(std::size_t degree)
        {
            return (degree >= MIN_POLY_DEGREE) && (degree <= MAX_POLY_DEGREE) &&
                   ((degree & (degree - 1)) == 0);
        }

        // The largest prime 1 (mod 2N) of bit_size bits, or 0 if there is
        // none.
        Data64 batching_plain_modulus(std::size_t degree, int bit_size)
        {
            try
            {
                return generate_primes_below(degree, bit_size, 1)[0];
            }
            catch (const ParameterError&)
            {
                return 0;
            }
        }

        // Throws ParameterError if t does not allow batching with degree.
        void check_batching(std::size_t degree, Data64 plain_modulus)
        {
            if (((plain_modulus - 1) % (2 * degree)) != 0)
            {
                throw ParameterError(
                    error_message("Invalid plaintext modulus ", plain_modulus,
                                  "! BGV with N = ", degree,
                                  " needs a prime 1 mod ", 2 * degree, "."));
            }
        }

        void check(const HEParams<Scheme::BGV>& params)
        {
            if (params.multiplicative_depth < 0)
            {
                throw ParameterError(error_message(
                    "Invalid multiplicative depth ",
                    params.multiplicative_depth, "! Expected 0 or more."));
            }
            if ((params.plain_modulus != 0) &&
                ((params.plain_modulus > static_cast<Data64>(INT_MAX)) ||
                 !is_prime(params.plain_modulus)))
            {
                throw ParameterError(error_message(
                    "Invalid plaintext modulus ", params.plain_modulus,
                    "! Expected 0 or a prime below 2^31."));
            }
            int min_plain_bit_size = calculate_bit_size(MIN_POLY_DEGREE) + 1;
            if ((params.plain_modulus == 0) &&
                ((params.plain_modulus_bit_size < min_plain_bit_size) ||
                 (params.plain_modulus_bit_size > max_plain_modulus_bit_size)))
            {
                throw ParameterError(
                    error_message("Invalid plaintext modulus bit size ",
                                  params.plain_modulus_bit_size, "! Expected ",
                                  min_plain_bit_size, " to ",
                                  max_plain_modulus_bit_size, "."));
            }
            if ((params.security_level == sec_level_type::none) &&
                (params.poly_modulus_degree == 0))
            {
                throw ParameterError(
                    "HEParams with sec_level_type::none needs a "
                    "poly_modulus_degree! Without a security limit there is "
                    "no smallest ring size to take.");
            }
            if ((params.poly_modulus_degree != 0) &&
                !supported_degree(params.poly_modulus_degree))
            {
                throw ParameterError(error_message(
                    "Invalid poly modulus degree ", params.poly_modulus_degree,
                    "! Expected 0 or a power of two from ", MIN_POLY_DEGREE,
                    " to ", MAX_POLY_DEGREE, "."));
            }
            if (params.special_modulus_count < 0)
            {
                throw ParameterError(error_message(
                    "Invalid special modulus count ",
                    params.special_modulus_count, "! Expected 0 or more."));
            }
        }

        bool has_explicit_moduli(const HEParams<Scheme::BGV>& params)
        {
            return !params.coeff_modulus_bit_sizes.empty() ||
                   !params.special_modulus_bit_sizes.empty() ||
                   !params.coeff_modulus.empty() ||
                   !params.special_modulus.empty();
        }

        // The ring size and the moduli of params with explicit moduli.
        void explicit_moduli(const HEParams<Scheme::BGV>& params,
                             HEParameterSet<Scheme::BGV>& parameters)
        {
            const HEParams<Scheme::BGV> defaults;
            bool bit_sizes = !params.coeff_modulus_bit_sizes.empty() ||
                             !params.special_modulus_bit_sizes.empty();
            bool primes = !params.coeff_modulus.empty() ||
                          !params.special_modulus.empty();
            if (bit_sizes && primes)
            {
                throw ParameterError("HEParams takes the moduli as bit sizes "
                                     "or as primes, not both!");
            }
            if ((params.multiplicative_depth !=
                 defaults.multiplicative_depth) ||
                (params.special_modulus_count !=
                 defaults.special_modulus_count))
            {
                throw ParameterError("HEParams with explicit moduli does not "
                                     "use multiplicative_depth "
                                     "and special_modulus_count! "
                                     "Leave them at their defaults.");
            }
            std::size_t q_count = bit_sizes
                                      ? params.coeff_modulus_bit_sizes.size()
                                      : params.coeff_modulus.size();
            std::size_t p_count = bit_sizes
                                      ? params.special_modulus_bit_sizes.size()
                                      : params.special_modulus.size();
            if ((q_count == 0) || (p_count == 0))
            {
                throw ParameterError("HEParams with explicit moduli needs at "
                                     "least one Q and one P modulus!");
            }
            if (primes && (params.poly_modulus_degree == 0))
            {
                throw ParameterError("HEParams with explicit primes needs a "
                                     "poly_modulus_degree, "
                                     "since the primes depend on it!");
            }

            int total = 0;
            if (bit_sizes)
            {
                for (int size : params.coeff_modulus_bit_sizes)
                {
                    total += size;
                }
                for (int size : params.special_modulus_bit_sizes)
                {
                    total += size;
                }
            }
            else
            {
                total = bit_count(params.coeff_modulus) +
                        bit_count(params.special_modulus);
            }
            std::size_t degree = (params.poly_modulus_degree != 0)
                                     ? params.poly_modulus_degree
                                     : MIN_POLY_DEGREE;
            while ((params.poly_modulus_degree == 0) &&
                   (degree < MAX_POLY_DEGREE) &&
                   (total > bit_limit(params.security_level, degree)))
            {
                degree *= 2;
            }
            if (total > bit_limit(params.security_level, degree))
            {
                throw ParameterError(error_message(
                    "The moduli of ", total, " bits do not fit ",
                    detail::name(params.security_level), " with N = ", degree,
                    ": the limit is ", bit_limit(params.security_level, degree),
                    " bits."));
            }

            parameters.security_level = params.security_level;
            parameters.poly_modulus_degree = degree;
            if (primes)
            {
                parameters.coeff_modulus = params.coeff_modulus;
                parameters.special_modulus = params.special_modulus;
                return;
            }
            std::vector<int> sizes = params.coeff_modulus_bit_sizes;
            sizes.insert(sizes.end(), params.special_modulus_bit_sizes.begin(),
                         params.special_modulus_bit_sizes.end());
            std::vector<Modulus64> generated = generate_primes(degree, sizes);
            for (std::size_t i = 0; i < generated.size(); i++)
            {
                (i < q_count ? parameters.coeff_modulus
                             : parameters.special_modulus)
                    .push_back(generated[i].value);
            }
        }
    } // namespace

    int HEParameterSet<Scheme::BGV>::total_bit_count() const
    {
        return bit_count(coeff_modulus) + bit_count(special_modulus);
    }

    int HEParameterSet<Scheme::BGV>::max_bit_count() const
    {
        return max_coeff_bit_count(security_level, poly_modulus_degree);
    }

    int HEParameterSet<Scheme::BGV>::digit_count() const
    {
        int q_count = static_cast<int>(coeff_modulus.size());
        int p_count = static_cast<int>(special_modulus.size());
        if (p_count == 0)
        {
            return 0;
        }
        return (q_count + p_count - 1) / p_count;
    }

    void HEParameterSet<Scheme::BGV>::apply(
        const HEContext<Scheme::BGV>& context) const
    {
        if (context->get_security_level() != security_level)
        {
            throw ParameterError(
                error_message("The context has the security level ",
                              detail::name(context->get_security_level()),
                              ", the parameters are for ",
                              detail::name(security_level), "!"));
        }
        context->set_poly_modulus_degree(poly_modulus_degree);
        context->set_coeff_modulus_values(coeff_modulus, special_modulus);
        context->set_plain_modulus(static_cast<int>(plain_modulus));
    }

    HEContext<Scheme::BGV> HEParameterSet<Scheme::BGV>::make_context() const
    {
        auto context = GenHEContext<Scheme::BGV>(security_level);
        apply(context);
        return context;
    }

    std::string HEParameterSet<Scheme::BGV>::to_string() const
    {
        std::ostringstream stream;
        auto bits = [&](const std::vector<Data64>& primes)
        {
            for (std::size_t i = 0; i < primes.size(); i++)
            {
                stream << (i == 0 ? "" : "+") << bit_length(primes[i]);
            }
        };
        stream << "HEParameterSet<BGV>(N=" << poly_modulus_degree << ", Q=";
        bits(coeff_modulus);
        stream << " bits, P=";
        bits(special_modulus);
        stream << " bits, total=" << total_bit_count();
        if (security_level != sec_level_type::none)
        {
            stream << "/" << max_bit_count();
        }
        stream << " bits, digits=" << digit_count() << ", t=" << plain_modulus
               << ", security=" << detail::name(security_level) << ")";
        return stream.str();
    }

    std::ostream& operator<<(std::ostream& os,
                             const HEParameterSet<Scheme::BGV>& parameters)
    {
        return os << parameters.to_string();
    }

    HEParameterSet<Scheme::BGV> HEParams<Scheme::BGV>::generate() const
    {
        check(*this);
        if (has_explicit_moduli(*this))
        {
            HEParameterSet<Scheme::BGV> parameters;
            explicit_moduli(*this, parameters);
            std::size_t degree = parameters.poly_modulus_degree;
            parameters.plain_modulus =
                (plain_modulus != 0)
                    ? plain_modulus
                    : batching_plain_modulus(degree, plain_modulus_bit_size);
            if (parameters.plain_modulus == 0)
            {
                throw ParameterError(error_message(
                    "No prime 1 mod ", 2 * degree, " has ",
                    plain_modulus_bit_size, " bits! Batching with N = ", degree,
                    " needs a plaintext modulus of at least ",
                    calculate_bit_size(degree) + 1, " bits."));
            }
            check_batching(degree, parameters.plain_modulus);
            return parameters;
        }

        int depth = multiplicative_depth;
        int min_special_count = std::max(special_modulus_count, 1);

        // The smallest ring size that fits Q and the P primes, or the given
        // one. A plaintext modulus for batching depends on the ring size.
        std::size_t degree =
            (poly_modulus_degree != 0) ? poly_modulus_degree : MIN_POLY_DEGREE;
        std::size_t max_degree =
            (poly_modulus_degree != 0) ? poly_modulus_degree : MAX_POLY_DEGREE;
        Data64 t;
        int limit;
        while (true)
        {
            t = (plain_modulus != 0)
                    ? plain_modulus
                    : batching_plain_modulus(degree, plain_modulus_bit_size);
            if (t == 0)
            {
                // Smaller ring sizes did not fit; larger ones need even
                // larger plaintext moduli.
                std::string smaller =
                    ((poly_modulus_degree == 0) && (degree > MIN_POLY_DEGREE))
                        ? error_message("Depth ", depth, " does not fit ",
                                        detail::name(security_level),
                                        " with N up to ", degree / 2,
                                        ", and no")
                        : std::string("No");
                throw ParameterError(error_message(
                    smaller, " prime 1 mod ", 2 * degree, " has ",
                    plain_modulus_bit_size, " bits! Batching with N = ", degree,
                    " needs a plaintext modulus of at least ",
                    calculate_bit_size(degree) + 1, " bits."));
            }
            limit = bit_limit(security_level, degree);
            if ((total_bit_count_for(degree, t, depth, min_special_count) <=
                 limit) ||
                (degree >= max_degree))
            {
                break;
            }
            degree *= 2;
        }

        int needed = total_bit_count_for(degree, t, depth, min_special_count);
        if (needed > limit)
        {
            int fitting_depth = -1;
            while (total_bit_count_for(degree, t, fitting_depth + 1,
                                       min_special_count) <= limit)
            {
                fitting_depth++;
            }
            std::string special =
                (special_modulus_count == 0)
                    ? std::string("one P prime")
                    : error_message(special_modulus_count, " P primes");
            std::string ring =
                (poly_modulus_degree != 0)
                    ? error_message("N = ", degree)
                    : error_message("any N up to ", MAX_POLY_DEGREE);
            std::string fitting =
                (fitting_depth < 0)
                    ? std::string("No depth fits.")
                    : error_message("At most depth ", fitting_depth, " fits.");
            throw ParameterError(error_message(
                "Depth ", depth, " with the plaintext modulus ", t,
                " does not fit ", detail::name(security_level), " with ", ring,
                ": Q and ", special, " need ", needed, " bits, the limit is ",
                limit, ". ", fitting));
        }

        check_batching(degree, t);
        std::vector<int> sizes = q_bit_sizes(degree, t, depth);

        // More P primes than Q primes make the keys larger without making
        // key switching faster; sec_level_type::none allows them anyway.
        int q_count = static_cast<int>(sizes.size());
        if ((special_modulus_count > q_count) &&
            (security_level != sec_level_type::none))
        {
            throw ParameterError(
                error_message("Invalid special modulus count ",
                              special_modulus_count, "! Expected 0 to ",
                              q_count, ", the number of Q primes of depth ",
                              depth, " with N = ", degree, "."));
        }
        int special_count = (special_modulus_count != 0)
                                ? special_modulus_count
                                : fitting_special_count(sizes, limit);

        HEParameterSet<Scheme::BGV> parameters;
        parameters.security_level = security_level;
        parameters.poly_modulus_degree = degree;
        parameters.plain_modulus = t;
        std::vector<Data64> excluded = {t};
        for (std::size_t i = 0; i < sizes.size();)
        {
            // The primes of one bit size together.
            std::size_t end = i;
            while ((end < sizes.size()) && (sizes[end] == sizes[i]))
            {
                end++;
            }
            std::vector<Data64> primes =
                generate_primes_below(degree, sizes[i], end - i, excluded);
            parameters.coeff_modulus.insert(parameters.coeff_modulus.end(),
                                            primes.begin(), primes.end());
            excluded.insert(excluded.end(), primes.begin(), primes.end());
            i = end;
        }
        parameters.special_modulus = generate_primes_below(
            degree, special_bit_size(sizes), special_count, excluded);

        return parameters;
    }

    HEContext<Scheme::BGV> HEParams<Scheme::BGV>::make_context() const
    {
        return generate().make_context();
    }

} // namespace heongpu
