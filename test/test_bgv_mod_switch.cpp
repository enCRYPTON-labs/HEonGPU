// Copyright 2024-2026 Alişah Özcan
// Copyright 2026 enCRYPTON-Labs
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#include <heongpu/heongpu.hpp>
#include <gtest/gtest.h>
#include <random>
#include <sstream>
#include <vector>

// BGV modulus switching and dropping down to the lowest level: the message,
// the correction factor and the noise budget.

namespace
{
    constexpr auto S = heongpu::Scheme::BGV;
    constexpr uint64_t t = 786433;

    uint64_t power_mod(uint64_t base, uint64_t exponent)
    {
        uint64_t result = 1;
        base %= t;
        while (exponent)
        {
            if (exponent & 1)
            {
                result = result * base % t;
            }
            base = base * base % t;
            exponent >>= 1;
        }
        return result;
    }
} // namespace

TEST(BGVModSwitch, Down_To_The_Lowest_Level)
{
    struct Case
    {
        int degree;
        std::vector<int> q_bits;
        std::vector<int> p_bits;
    };
    const std::vector<Case> cases = {
        {4096, {36, 36}, {37}},
        {8192, {50, 40, 40, 40}, {51, 51}},
        {16384, {54, 54, 54, 54, 55, 55, 55}, {55, 55, 55}},
        {32768,
         {58, 58, 58, 58, 58, 58, 58, 58, 58, 58, 58, 58, 58, 58},
         {59, 59, 59, 59}},
    };

    unsigned seed = 1;
    for (const Case& c : cases)
    {
        auto context = heongpu::GenHEContext<S>(heongpu::sec_level_type::none);
        context->set_poly_modulus_degree(c.degree);
        context->set_coeff_modulus_bit_sizes(c.q_bits, c.p_bits);
        context->set_plain_modulus(t);
        context->generate();

        heongpu::HEKeyGenerator<S> keygen(context);
        auto secret_key = keygen.secret_key();
        auto public_key = keygen.public_key(secret_key);
        heongpu::HEEncoder<S> encoder(context);
        heongpu::HEEncryptor<S> encryptor(context, public_key);
        heongpu::HEDecryptor<S> decryptor(context, secret_key);
        heongpu::HEArithmeticOperator<S> operators(context, encoder);

        std::mt19937 gen(seed++);
        std::uniform_int_distribution<uint64_t> dis(0, t - 1);
        std::vector<uint64_t> message(c.degree);
        for (auto& value : message)
        {
            value = dis(gen);
        }
        heongpu::Plaintext<S> plaintext(context);
        encoder.encode(plaintext, message);
        auto switched = encryptor.encrypt(plaintext);
        auto dropped = switched;

        const auto primes = context->get_key_modulus();
        uint64_t expected_factor = 1;
        const int levels = int(c.q_bits.size());
        for (int depth = 1; depth < levels; depth++)
        {
            const int budget_before =
                decryptor.remainder_noise_budget(switched);
            const int dropped_before =
                decryptor.remainder_noise_budget(dropped);

            operators.mod_switch_inplace(switched);
            operators.mod_drop_inplace(dropped);
            ASSERT_EQ(switched.depth(), depth);
            ASSERT_EQ(dropped.depth(), depth);
            EXPECT_EQ(switched.level(), levels - 1 - depth);

            // The correction factor is multiplied by q^-1 mod t.
            const uint64_t q = primes[levels - depth].value;
            expected_factor = expected_factor * power_mod(q % t, t - 2) % t;
            EXPECT_EQ(switched.correction_factor(), expected_factor);
            EXPECT_EQ(dropped.correction_factor(), 1u);

            std::vector<uint64_t> result;
            encoder.decode(result, decryptor.decrypt(switched));
            EXPECT_EQ(result, message)
                << "N = " << c.degree << ", depth " << depth << " (mod_switch)";
            encoder.decode(result, decryptor.decrypt(dropped));
            EXPECT_EQ(result, message)
                << "N = " << c.degree << ", depth " << depth << " (mod_drop)";

            // Dropping a prime takes its bits from the budget; switching
            // leaves at least as much, up to the rounding of the bit counts.
            const int q_bits = c.q_bits[levels - depth];
            const int dropped_budget =
                decryptor.remainder_noise_budget(dropped);
            EXPECT_LE(dropped_budget, dropped_before - q_bits + 1);
            EXPECT_GE(decryptor.remainder_noise_budget(switched),
                      dropped_budget - 1);
            EXPECT_LE(decryptor.remainder_noise_budget(switched),
                      budget_before);
        }

        EXPECT_THROW(operators.mod_switch_inplace(switched),
                     heongpu::LevelMismatchError);
        EXPECT_THROW(operators.mod_drop_inplace(dropped),
                     heongpu::LevelMismatchError);
    }
}

TEST(BGVModSwitch, Serialization_Keeps_Depth_And_Correction_Factor)
{
    auto context = heongpu::GenHEContext<S>(heongpu::sec_level_type::none);
    context->set_poly_modulus_degree(4096);
    context->set_coeff_modulus_bit_sizes({36, 36, 36}, {37});
    context->set_plain_modulus(t);
    context->generate();

    heongpu::HEKeyGenerator<S> keygen(context);
    auto secret_key = keygen.secret_key();
    auto public_key = keygen.public_key(secret_key);
    heongpu::HEEncoder<S> encoder(context);
    heongpu::HEEncryptor<S> encryptor(context, public_key);
    heongpu::HEDecryptor<S> decryptor(context, secret_key);
    heongpu::HEArithmeticOperator<S> operators(context, encoder);

    std::vector<uint64_t> message(4096);
    for (int i = 0; i < 4096; i++)
    {
        message[i] = (uint64_t(i) * 7919) % t;
    }
    heongpu::Plaintext<S> plaintext(context);
    encoder.encode(plaintext, message);
    auto ciphertext = operators.mod_switch(encryptor.encrypt(plaintext));

    std::stringstream stream;
    ciphertext.save(stream);
    heongpu::Ciphertext<S> loaded(context);
    loaded.load(stream);
    EXPECT_EQ(loaded.depth(), 1);
    EXPECT_EQ(loaded.correction_factor(), ciphertext.correction_factor());

    std::vector<uint64_t> result;
    encoder.decode(result, decryptor.decrypt(loaded));
    EXPECT_EQ(result, message);
}

TEST(BGVModSwitch, Switch_To_A_Correction_Factor)
{
    auto context = heongpu::GenHEContext<S>(heongpu::sec_level_type::none);
    context->set_poly_modulus_degree(8192);
    context->set_coeff_modulus_bit_sizes({50, 45, 45, 45}, {51});
    context->set_plain_modulus(t);
    context->generate();

    heongpu::HEKeyGenerator<S> keygen(context);
    auto secret_key = keygen.secret_key();
    auto public_key = keygen.public_key(secret_key);
    heongpu::HEEncoder<S> encoder(context);
    heongpu::HEEncryptor<S> encryptor(context, public_key);
    heongpu::HEDecryptor<S> decryptor(context, secret_key);
    heongpu::HEArithmeticOperator<S> operators(context, encoder);

    std::vector<uint64_t> message(8192);
    for (int i = 0; i < 8192; i++)
    {
        message[i] = (uint64_t(i) * 104729) % t;
    }
    heongpu::Plaintext<S> plaintext(context);
    encoder.encode(plaintext, message);
    auto ciphertext = encryptor.encrypt(plaintext);

    // The correction factor mod_switch gives, and a given one, which costs
    // no noise budget against it.
    heongpu::Ciphertext<S> plain_switch(context);
    operators.mod_switch_to(ciphertext, plain_switch, 2);
    heongpu::Ciphertext<S> to_factor(context);
    operators.mod_switch_to(ciphertext, to_factor, 2, 12345);
    EXPECT_EQ(plain_switch.depth(), 2);
    EXPECT_EQ(to_factor.depth(), 2);
    EXPECT_EQ(to_factor.correction_factor(), 12345u);
    EXPECT_GE(decryptor.remainder_noise_budget(to_factor),
              decryptor.remainder_noise_budget(plain_switch) - 1);

    std::vector<uint64_t> result;
    encoder.decode(result, decryptor.decrypt(to_factor));
    EXPECT_EQ(result, message);

    // Added to a ciphertext of that correction factor without balancing.
    auto sum = operators.add(to_factor, to_factor);
    EXPECT_EQ(sum.correction_factor(), 12345u);

    heongpu::Ciphertext<S> invalid(context);
    EXPECT_THROW(operators.mod_switch_to(to_factor, invalid, 1),
                 heongpu::LevelMismatchError);
    EXPECT_THROW(operators.mod_switch_to(to_factor, invalid, 2, 7),
                 heongpu::LevelMismatchError);
}
