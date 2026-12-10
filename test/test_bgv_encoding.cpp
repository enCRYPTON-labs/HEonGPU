// Copyright 2024-2026 Alişah Özcan
// Copyright 2026 enCRYPTON-Labs
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#include <heongpu/heongpu.hpp>
#include <gtest/gtest.h>
#include <random>
#include <vector>

// The BGV encoder: batching of vectors modulo t into the slots of a
// plaintext and back.

namespace
{
    constexpr auto S = heongpu::Scheme::BGV;
    constexpr int plain_modulus = 786433; // 1 mod 2 * 2^16

    heongpu::HEContext<S> make_context(int degree)
    {
        auto context = heongpu::GenHEContext<S>(heongpu::sec_level_type::none);
        context->set_poly_modulus_degree(degree);
        context->set_coeff_modulus_bit_sizes({50, 50}, {51});
        context->set_plain_modulus(plain_modulus);
        context->generate();
        return context;
    }
} // namespace

TEST(BGVEncoding, Encode_Decode)
{
    std::mt19937 gen(1);
    std::uniform_int_distribution<uint64_t> dis(0, plain_modulus - 1);
    for (int log_degree = 12; log_degree <= 16; log_degree++)
    {
        const int degree = 1 << log_degree;
        auto context = make_context(degree);
        heongpu::HEEncoder<S> encoder(context);
        EXPECT_EQ(encoder.slot_count(), degree);

        std::vector<uint64_t> message(degree);
        for (auto& value : message)
        {
            value = dis(gen);
        }

        heongpu::Plaintext<S> plaintext(context);
        encoder.encode(plaintext, message);
        std::vector<uint64_t> decoded;
        encoder.decode(decoded, plaintext);
        EXPECT_EQ(decoded, message) << "N = " << degree;
    }
}

TEST(BGVEncoding, Signed_Encode_Decode)
{
    constexpr int degree = 8192;
    auto context = make_context(degree);
    heongpu::HEEncoder<S> encoder(context);

    std::mt19937 gen(2);
    std::uniform_int_distribution<int64_t> dis(-(plain_modulus - 1) / 2,
                                               (plain_modulus - 1) / 2);
    std::vector<int64_t> message(degree);
    for (auto& value : message)
    {
        value = dis(gen);
    }

    heongpu::Plaintext<S> plaintext(context);
    encoder.encode(plaintext, message);
    std::vector<int64_t> decoded;
    encoder.decode(decoded, plaintext);
    EXPECT_EQ(decoded, message);
}
