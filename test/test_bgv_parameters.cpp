// Copyright 2024-2026 Alişah Özcan
// Copyright 2026 enCRYPTON-Labs
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#include <heongpu/heongpu.hpp>
#include <gtest/gtest.h>
#include <algorithm>
#include <random>
#include <string>
#include <vector>

// The BGV parameter generator: the parameters never exceed the security
// limit and take the smallest ring size, Q has one prime per multiplication
// and one for the lowest level, and a computation of the requested depth with
// a mod_switch after every multiplication decrypts correctly with about the
// noise margin left.

namespace
{
    constexpr auto S = heongpu::Scheme::BGV;
    using Params = heongpu::HEParams<S>;
    using Level = heongpu::sec_level_type;

    // Runs function, expects it to throw ParameterError and returns the
    // message.
    template <typename F> std::string message_of(F function)
    {
        try
        {
            function();
        }
        catch (const heongpu::ParameterError& error)
        {
            return error.what();
        }
        ADD_FAILURE() << "no ParameterError";
        return "";
    }

    int bit_length(Data64 value)
    {
        return 64 - __builtin_clzll(value);
    }

    Params params(int depth, int plain_bits = 20, Level level = Level::sec128)
    {
        Params p;
        p.multiplicative_depth = depth;
        p.plain_modulus_bit_size = plain_bits;
        p.security_level = level;
        return p;
    }
} // namespace

TEST(BGVParameters, Never_Exceed_The_Security_Limit)
{
    for (Level level : {Level::sec128, Level::sec192, Level::sec256})
    {
        for (int plain_bits : {17, 20, 25, 30})
        {
            int fitted = 0;
            for (int depth = 0; depth <= 60; depth++)
            {
                Params p = params(depth, plain_bits, level);
                heongpu::HEParameterSet<S> set;
                try
                {
                    set = p.generate();
                }
                catch (const heongpu::ParameterError&)
                {
                    // Deeper computations do not fit either.
                    EXPECT_THROW(
                        params(depth + 1, plain_bits, level).generate(),
                        heongpu::ParameterError);
                    break;
                }
                fitted++;
                SCOPED_TRACE(set.to_string());
                std::size_t n = set.poly_modulus_degree;
                EXPECT_LE(set.total_bit_count(), set.max_bit_count());

                // One prime per multiplication and one for the lowest level,
                // which is larger by the margin minus log2(N) / 2 + 1.
                int q_count = int(set.coeff_modulus.size());
                EXPECT_EQ(q_count, depth + 1);
                int log_n = 63 - __builtin_clzll(n);
                int lowest = bit_length(set.coeff_modulus[0]);
                for (int i = 1; i < q_count; i++)
                {
                    EXPECT_EQ(bit_length(set.coeff_modulus[i]),
                              lowest - 10 + (log_n + 1) / 2 + 1);
                }

                // P primes with a bit more than the largest Q prime, at most
                // 60, distinct from the Q primes and t.
                int largest = 0;
                for (Data64 q : set.coeff_modulus)
                {
                    largest = std::max(largest, bit_length(q));
                    EXPECT_EQ(q % (2 * n), 1u);
                }
                int p_count = int(set.special_modulus.size());
                int p_bits = std::min(largest + 1, 60);
                for (Data64 prime : set.special_modulus)
                {
                    EXPECT_EQ(bit_length(prime), p_bits);
                    EXPECT_EQ(prime % (2 * n), 1u);
                    EXPECT_NE(prime, set.plain_modulus);
                    for (Data64 q : set.coeff_modulus)
                    {
                        EXPECT_NE(prime, q);
                    }
                }
                int digits = set.digit_count();
                EXPECT_GE(p_count, 1);
                EXPECT_LE(p_count, q_count);
                EXPECT_EQ(p_count, (q_count + digits - 1) / digits);

                // A batching plaintext modulus of the requested size, below
                // every prime.
                EXPECT_TRUE(heongpu::is_prime(set.plain_modulus));
                EXPECT_EQ(set.plain_modulus % (2 * n), 1u);
                EXPECT_EQ(bit_length(set.plain_modulus), plain_bits);
                EXPECT_LT(bit_length(set.plain_modulus), lowest);

                // The smallest ring size.
                if (n > 4096)
                {
                    Params smaller = p;
                    smaller.poly_modulus_degree = n / 2;
                    EXPECT_THROW(smaller.generate(), heongpu::ParameterError);
                }

                EXPECT_NO_THROW(set.make_context()->generate());
            }
            EXPECT_GT(fitted, 0);
        }
    }
}

TEST(BGVParameters, Given_Plaintext_Modulus_And_Ring_Size)
{
    Params p = params(3);
    p.plain_modulus = 65537;
    auto set = p.generate();
    EXPECT_EQ(set.plain_modulus, 65537u);

    p.poly_modulus_degree = 32768;
    set = p.generate();
    EXPECT_EQ(set.poly_modulus_degree, 32768u);

    // 65537 is not 1 mod 2 * 2^16.
    p.poly_modulus_degree = 65536;
    EXPECT_EQ(message_of([&] { p.generate(); }),
              "Invalid plaintext modulus 65537! BGV with N = 65536 needs a "
              "prime 1 mod 131072.");

    Params composite = params(3);
    composite.plain_modulus = 65536 + 1 + 65536;
    EXPECT_THROW(composite.generate(), heongpu::ParameterError);
}

TEST(BGVParameters, Given_Special_Count)
{
    Params p = params(6);
    auto set = p.generate();
    ASSERT_GT(set.special_modulus.size(), 1u);
    p.special_modulus_count = 1;
    set = p.generate();
    EXPECT_EQ(set.special_modulus.size(), 1u);
    EXPECT_EQ(set.digit_count(), 7);

    // At most one P prime per Q prime.
    Params q = params(1);
    q.special_modulus_count = 3;
    EXPECT_THROW(q.generate(), heongpu::ParameterError);
}

TEST(BGVParameters, Too_Deep)
{
    std::string message = message_of([] { params(200).generate(); });
    EXPECT_NE(message.find("Depth 200 with the plaintext modulus"),
              std::string::npos)
        << message;
    EXPECT_NE(message.find("At most depth"), std::string::npos) << message;
}

TEST(BGVParameters, Invalid_Requests)
{
    EXPECT_THROW(params(-1).generate(), heongpu::ParameterError);
    EXPECT_THROW(params(3, 13).generate(), heongpu::ParameterError);
    EXPECT_THROW(params(3, 31).generate(), heongpu::ParameterError);

    Params p = params(3);
    p.plain_modulus = 1;
    EXPECT_THROW(p.generate(), heongpu::ParameterError);
    p.plain_modulus = Data64(1) << 31;
    EXPECT_THROW(p.generate(), heongpu::ParameterError);

    Params q = params(3);
    q.poly_modulus_degree = 10000;
    EXPECT_THROW(q.generate(), heongpu::ParameterError);
    q.poly_modulus_degree = 0;
    q.special_modulus_count = -1;
    EXPECT_THROW(q.generate(), heongpu::ParameterError);

    Params none = params(3, 20, Level::none);
    EXPECT_THROW(none.generate(), heongpu::ParameterError);
    none.poly_modulus_degree = 8192;
    auto set = none.generate();
    EXPECT_EQ(set.special_modulus.size(), set.coeff_modulus.size());
    EXPECT_NO_THROW(set.make_context()->generate());
}

TEST(BGVParameters, Apply_Checks_The_Security_Level)
{
    auto set = params(3).generate();
    auto context = heongpu::GenHEContext<S>(Level::sec256);
    EXPECT_THROW(set.apply(context), heongpu::ParameterError);
}

// Squares a ciphertext depth times, each followed by mod_switch.
class BGVParametersCircuit
    : public ::testing::TestWithParam<std::pair<int, int>>
{
};

TEST_P(BGVParametersCircuit, Leaves_The_Margin)
{
    auto [depth, plain_bits] = GetParam();
    auto set = params(depth, plain_bits).generate();
    SCOPED_TRACE(set.to_string());

    auto context = set.make_context();
    context->generate();
    heongpu::HEKeyGenerator<S> generator(context);
    auto secret_key = generator.secret_key();
    auto public_key = generator.public_key(secret_key);
    auto relin_key = generator.relin_key(secret_key);
    heongpu::HEEncoder<S> encoder(context);
    heongpu::HEEncryptor<S> encryptor(context, public_key);
    heongpu::HEDecryptor<S> decryptor(context, secret_key);
    heongpu::HEArithmeticOperator<S> operators(context, encoder);

    std::size_t n = set.poly_modulus_degree;
    Data64 t = set.plain_modulus;
    std::mt19937_64 random(7);
    std::vector<uint64_t> message(n);
    for (auto& value : message)
    {
        value = random() % t;
    }

    heongpu::Plaintext<S> plaintext(context);
    encoder.encode(plaintext, message);
    auto ciphertext = encryptor.encrypt(plaintext);
    std::vector<uint64_t> expected = message;
    for (int level = 0; level < depth; level++)
    {
        operators.multiply_relinearize_mod_switch(ciphertext, ciphertext,
                                                  ciphertext, relin_key);
        for (auto& value : expected)
        {
            value = static_cast<uint64_t>(
                (static_cast<unsigned __int128>(value) * value) % t);
        }
    }
    EXPECT_EQ(ciphertext.level(), 0);

    // The lowest prime keeps the margin of 10 bits above the noise.
    int budget = decryptor.remainder_noise_budget(ciphertext);
    EXPECT_GE(budget, 8);
    EXPECT_LE(budget, 14);

    std::vector<uint64_t> values;
    encoder.decode(values, decryptor.decrypt(ciphertext));
    EXPECT_EQ(values, expected);
}

INSTANTIATE_TEST_SUITE_P(
    Depths, BGVParametersCircuit,
    ::testing::Values(std::make_pair(0, 20), std::make_pair(1, 20),
                      std::make_pair(2, 17), std::make_pair(4, 20),
                      std::make_pair(6, 25), std::make_pair(10, 20),
                      std::make_pair(8, 30), std::make_pair(20, 20),
                      std::make_pair(30, 20)));

TEST(BGVParameters, Explicit_Moduli)
{
    Params params;
    params.coeff_modulus_bit_sizes = {50, 50};
    params.special_modulus_bit_sizes = {50};
    auto set = params.generate();
    EXPECT_EQ(set.poly_modulus_degree, 8192u);
    EXPECT_EQ(set.total_bit_count(), 150);
    auto context = set.make_context();
    context->generate();
    auto by_hand = heongpu::GenHEContext<S>(Level::sec128);
    by_hand->set_poly_modulus_degree(8192);
    by_hand->set_coeff_modulus_bit_sizes({50, 50}, {50});
    by_hand->set_plain_modulus(static_cast<int>(set.plain_modulus));
    by_hand->generate();
    EXPECT_EQ(context->context_id(), by_hand->context_id());

    heongpu::HESession<S> session(params);
    std::vector<std::uint64_t> xs(session.slot_count(), 3);
    auto x = session.encrypt(xs);
    EXPECT_EQ(session.decrypt(x * x)[5], 9u);

    Params depth = params;
    depth.multiplicative_depth = 3;
    EXPECT_THROW(depth.generate(), heongpu::ParameterError);
}
