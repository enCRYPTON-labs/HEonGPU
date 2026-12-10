// Copyright 2024-2026 Alişah Özcan
// Copyright 2026 enCRYPTON-Labs
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#include <heongpu/heongpu.hpp>
#include <gtest/gtest.h>
#include <random>
#include <vector>

// BGV multiplications: multiply with relinearize, the fused
// multiply_relinearize, chains with modulus switching down to the lowest
// level, the correction factor and multiply_power_of_X.

namespace
{
    constexpr auto S = heongpu::Scheme::BGV;
    constexpr uint64_t t = 786433;

    struct Parameters
    {
        int degree;
        std::vector<int> q_bits;
        std::vector<int> p_bits;
    };

    struct Party
    {
        explicit Party(const Parameters& parameters)
            : context(make_context(parameters)), keygen(context),
              secret_key(keygen.secret_key()),
              public_key(keygen.public_key(secret_key)),
              relin_key(keygen.relin_key(secret_key)), encoder(context),
              encryptor(context, public_key), decryptor(context, secret_key),
              operators(context, encoder)
        {
        }

        static heongpu::HEContext<S> make_context(const Parameters& parameters)
        {
            auto context =
                heongpu::GenHEContext<S>(heongpu::sec_level_type::none);
            context->set_poly_modulus_degree(parameters.degree);
            context->set_coeff_modulus_bit_sizes(parameters.q_bits,
                                                 parameters.p_bits);
            context->set_plain_modulus(t);
            context->generate();
            return context;
        }

        heongpu::Ciphertext<S> encrypt(const std::vector<uint64_t>& message)
        {
            heongpu::Plaintext<S> plaintext(context);
            encoder.encode(plaintext, message);
            return encryptor.encrypt(plaintext);
        }

        std::vector<uint64_t> decrypt(const heongpu::Ciphertext<S>& ciphertext)
        {
            std::vector<uint64_t> result;
            encoder.decode(result, decryptor.decrypt(ciphertext));
            return result;
        }

        heongpu::HEContext<S> context;
        heongpu::HEKeyGenerator<S> keygen;
        heongpu::Secretkey<S> secret_key;
        heongpu::Publickey<S> public_key;
        heongpu::Relinkey<S> relin_key;
        heongpu::HEEncoder<S> encoder;
        heongpu::HEEncryptor<S> encryptor;
        heongpu::HEDecryptor<S> decryptor;
        heongpu::HEArithmeticOperator<S> operators;
    };

    std::vector<uint64_t> random_message(int size, unsigned seed)
    {
        std::mt19937 gen(seed);
        std::uniform_int_distribution<uint64_t> dis(0, t - 1);
        std::vector<uint64_t> message(size);
        for (auto& value : message)
        {
            value = dis(gen);
        }
        return message;
    }

    std::vector<uint64_t> product(const std::vector<uint64_t>& a,
                                  const std::vector<uint64_t>& b)
    {
        std::vector<uint64_t> result(a.size());
        for (size_t i = 0; i < a.size(); i++)
        {
            result[i] = (a[i] * b[i]) % t;
        }
        return result;
    }

    const std::vector<Parameters> cases = {
        {4096, {36, 36}, {37}},
        {8192, {54, 54, 54}, {55}},
        {8192, {54, 54, 54}, {55, 55}},
        {16384, {54, 54, 54, 54, 55, 55, 55}, {55, 55, 55}},
        {32768,
         {58, 58, 58, 58, 58, 58, 58, 58, 58, 58, 58, 58, 58, 58},
         {59, 59, 59, 59}},
    };
} // namespace

TEST(BGVMultiplication, Multiply_Relinearize)
{
    unsigned seed = 1;
    for (const Parameters& parameters : cases)
    {
        Party party(parameters);
        const auto a = random_message(parameters.degree, seed++);
        const auto b = random_message(parameters.degree, seed++);
        auto ca = party.encrypt(a);
        auto cb = party.encrypt(b);

        auto product3 = party.operators.multiply(ca, cb);
        EXPECT_EQ(product3.size(), 3);
        EXPECT_TRUE(product3.relinearization_required());
        party.operators.relinearize_inplace(product3, party.relin_key);
        EXPECT_EQ(product3.size(), 2);
        EXPECT_EQ(party.decrypt(product3), product(a, b))
            << "N = " << parameters.degree << ", " << parameters.p_bits.size()
            << " P primes";

        auto fused =
            party.operators.multiply_relinearize(ca, cb, party.relin_key);
        EXPECT_EQ(party.decrypt(fused), product(a, b));
        EXPECT_GT(party.decryptor.remainder_noise_budget(fused), 0);

        party.operators.multiply_inplace(ca, cb);
        party.operators.relinearize_inplace(ca, party.relin_key);
        EXPECT_EQ(party.decrypt(ca), product(a, b));
    }
}

TEST(BGVMultiplication, Chain_With_Modulus_Switching)
{
    unsigned seed = 11;
    for (const Parameters& parameters : cases)
    {
        Party party(parameters);
        auto expected = random_message(parameters.degree, seed++);
        auto ciphertext = party.encrypt(expected);

        // One multiplication by a fresh factor per level.
        const int levels = int(parameters.q_bits.size());
        for (int depth = 0; depth + 1 < levels; depth++)
        {
            const auto factor = random_message(parameters.degree, seed++);
            auto factor_ciphertext = party.encrypt(factor);
            for (int i = 0; i < depth; i++)
            {
                party.operators.mod_drop_inplace(factor_ciphertext);
            }
            party.operators.multiply_relinearize_mod_switch(
                ciphertext, factor_ciphertext, ciphertext, party.relin_key);
            expected = product(expected, factor);
            ASSERT_EQ(ciphertext.depth(), depth + 1);
            EXPECT_EQ(party.decrypt(ciphertext), expected)
                << "N = " << parameters.degree << ", depth " << depth + 1;
        }
        EXPECT_GT(party.decryptor.remainder_noise_budget(ciphertext), 0);
    }
}

TEST(BGVMultiplication, Correction_Factors_Multiply)
{
    Party party({16384, {54, 54, 54, 54, 55, 55, 55}, {55, 55}});
    const auto a = random_message(16384, 31);
    const auto b = random_message(16384, 32);
    auto ca = party.encrypt(a);
    auto cb = party.encrypt(b);
    party.operators.mod_switch_inplace(ca);
    party.operators.mod_drop_inplace(ca);
    party.operators.mod_switch_inplace(cb);
    party.operators.mod_switch_inplace(cb);

    auto result = party.operators.multiply_relinearize(ca, cb, party.relin_key);
    EXPECT_EQ(result.correction_factor(),
              ca.correction_factor() * cb.correction_factor() % t);
    EXPECT_EQ(party.decrypt(result), product(a, b));

    // Square after a switch and add a ciphertext of another correction
    // factor at the same level.
    party.operators.mod_switch_inplace(result);
    auto square = party.operators.multiply_relinearize_mod_switch(
        result, result, party.relin_key);
    party.operators.mod_switch_inplace(cb);
    party.operators.mod_switch_inplace(cb);
    ASSERT_EQ(square.depth(), cb.depth());
    ASSERT_NE(square.correction_factor(), cb.correction_factor());
    auto sum = party.operators.add(square, cb);
    auto expected = product(product(a, b), product(a, b));
    for (size_t i = 0; i < expected.size(); i++)
    {
        expected[i] = (expected[i] + b[i]) % t;
    }
    EXPECT_EQ(party.decrypt(sum), expected);
}

TEST(BGVMultiplication, Multiply_Power_Of_X)
{
    Party party({8192, {54, 54, 54}, {55}});
    const auto a = random_message(8192, 41);
    auto ca = party.encrypt(a);
    party.operators.mod_switch_inplace(ca);

    // X^N = -1.
    heongpu::Ciphertext<S> negated(party.context);
    party.operators.multiply_power_of_X(ca, negated, 8192);
    auto expected = a;
    for (auto& value : expected)
    {
        value = (t - value) % t;
    }
    EXPECT_EQ(party.decrypt(negated), expected);

    // X^k * X^(2N - k) = 1.
    heongpu::Ciphertext<S> shifted(party.context);
    party.operators.multiply_power_of_X(ca, shifted, 123);
    party.operators.multiply_power_of_X(shifted, shifted, 2 * 8192 - 123);
    EXPECT_EQ(party.decrypt(shifted), a);
    EXPECT_EQ(shifted.correction_factor(), ca.correction_factor());

    EXPECT_THROW(party.operators.multiply_power_of_X(ca, shifted, 2 * 8192),
                 heongpu::ParameterError);
}

TEST(BGVMultiplication, Levels_Must_Match)
{
    Party party({4096, {36, 36}, {37}});
    auto ca = party.encrypt(random_message(4096, 51));
    auto cb = party.encrypt(random_message(4096, 52));
    party.operators.mod_switch_inplace(cb);
    EXPECT_THROW(party.operators.multiply(ca, cb), heongpu::LevelMismatchError);
    EXPECT_THROW(party.operators.multiply_relinearize(ca, cb, party.relin_key),
                 heongpu::LevelMismatchError);
}
