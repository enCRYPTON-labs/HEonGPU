// Copyright 2024-2026 Alişah Özcan
// Copyright 2026 enCRYPTON-Labs
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#include <heongpu/heongpu.hpp>
#include <gtest/gtest.h>
#include <optional>
#include <random>
#include <vector>

// BGV additions, subtractions, negations and plaintext operations, at the top
// and at lower levels and with different correction factors.

namespace
{
    constexpr auto S = heongpu::Scheme::BGV;
    constexpr int degree = 8192;
    constexpr uint64_t t = 786433;

    std::vector<uint64_t> random_message(unsigned seed)
    {
        std::mt19937 gen(seed);
        std::uniform_int_distribution<uint64_t> dis(0, t - 1);
        std::vector<uint64_t> message(degree);
        for (auto& value : message)
        {
            value = dis(gen);
        }
        return message;
    }

    struct Fixture
    {
        Fixture()
            : context(make_context()), keygen(context), secret_key(context),
              public_key(context), encoder(context), operators(context, encoder)
        {
            keygen.generate_secret_key(secret_key);
            keygen.generate_public_key(public_key, secret_key);
            encryptor.emplace(context, public_key);
            decryptor.emplace(context, secret_key);
        }

        static heongpu::HEContext<S> make_context()
        {
            auto context =
                heongpu::GenHEContext<S>(heongpu::sec_level_type::none);
            context->set_poly_modulus_degree(degree);
            context->set_coeff_modulus_bit_sizes({54, 54, 54, 54}, {55, 55});
            context->set_plain_modulus(t);
            context->generate();
            return context;
        }

        heongpu::Plaintext<S> encode(const std::vector<uint64_t>& message)
        {
            heongpu::Plaintext<S> plaintext(context);
            encoder.encode(plaintext, message);
            return plaintext;
        }

        heongpu::Ciphertext<S> encrypt(const std::vector<uint64_t>& message)
        {
            return encryptor->encrypt(encode(message));
        }

        std::vector<uint64_t> decrypt(const heongpu::Ciphertext<S>& ciphertext)
        {
            std::vector<uint64_t> result;
            encoder.decode(result, decryptor->decrypt(ciphertext));
            return result;
        }

        heongpu::HEContext<S> context;
        heongpu::HEKeyGenerator<S> keygen;
        heongpu::Secretkey<S> secret_key;
        heongpu::Publickey<S> public_key;
        heongpu::HEEncoder<S> encoder;
        heongpu::HEArithmeticOperator<S> operators;
        std::optional<heongpu::HEEncryptor<S>> encryptor;
        std::optional<heongpu::HEDecryptor<S>> decryptor;
    };

    std::vector<uint64_t> combine(const std::vector<uint64_t>& a,
                                  const std::vector<uint64_t>& b, int sign)
    {
        std::vector<uint64_t> result(a.size());
        for (size_t i = 0; i < a.size(); i++)
        {
            result[i] = (sign > 0) ? (a[i] + b[i]) % t : (a[i] + t - b[i]) % t;
        }
        return result;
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
} // namespace

TEST(BGVAddition, Add_Sub_Negate)
{
    Fixture f;
    const auto a = random_message(1);
    const auto b = random_message(2);
    auto ca = f.encrypt(a);
    auto cb = f.encrypt(b);

    EXPECT_EQ(f.decrypt(f.operators.add(ca, cb)), combine(a, b, 1));
    EXPECT_EQ(f.decrypt(f.operators.sub(ca, cb)), combine(a, b, -1));
    EXPECT_EQ(f.decrypt(f.operators.negate(ca)),
              combine(std::vector<uint64_t>(degree, 0), a, -1));

    f.operators.add_inplace(ca, cb);
    EXPECT_EQ(f.decrypt(ca), combine(a, b, 1));
    f.operators.sub_inplace(ca, cb);
    EXPECT_EQ(f.decrypt(ca), a);
    f.operators.negate_inplace(ca);
    f.operators.negate_inplace(ca);
    EXPECT_EQ(f.decrypt(ca), a);
}

TEST(BGVAddition, Different_Correction_Factors)
{
    Fixture f;
    const auto a = random_message(3);
    const auto b = random_message(4);
    auto ca = f.encrypt(a);
    auto cb = f.encrypt(b);

    // mod_switch changes the correction factor, mod_drop does not.
    f.operators.mod_switch_inplace(ca);
    f.operators.mod_drop_inplace(cb);
    ASSERT_EQ(ca.depth(), cb.depth());
    ASSERT_NE(ca.correction_factor(), cb.correction_factor());

    auto sum = f.operators.add(ca, cb);
    EXPECT_EQ(f.decrypt(sum), combine(a, b, 1));
    auto difference = f.operators.sub(cb, ca);
    EXPECT_EQ(f.decrypt(difference), combine(b, a, -1));

    // Twice switched against once switched and dropped.
    f.operators.mod_switch_inplace(ca);
    f.operators.mod_switch_inplace(cb);
    ASSERT_NE(ca.correction_factor(), cb.correction_factor());
    f.operators.sub_inplace(ca, cb);
    EXPECT_EQ(f.decrypt(ca), combine(a, b, -1));
}

TEST(BGVAddition, Plaintext_Operations)
{
    Fixture f;
    const auto a = random_message(5);
    const auto b = random_message(6);
    auto plain_b = f.encode(b);
    heongpu::Plaintext<S> ntt_b(f.context);
    f.operators.transform_to_ntt(plain_b, ntt_b);
    EXPECT_TRUE(ntt_b.in_ntt_domain());

    auto ca = f.encrypt(a);
    for (int depth = 0; depth < 4; depth++)
    {
        ASSERT_EQ(ca.depth(), depth);
        for (const auto* plain : {&plain_b, &ntt_b})
        {
            EXPECT_EQ(f.decrypt(f.operators.add_plain(ca, *plain)),
                      combine(a, b, 1))
                << "depth " << depth;
            EXPECT_EQ(f.decrypt(f.operators.sub_plain(ca, *plain)),
                      combine(a, b, -1))
                << "depth " << depth;
            EXPECT_EQ(f.decrypt(f.operators.multiply_plain(ca, *plain)),
                      product(a, b))
                << "depth " << depth;
        }
        if (depth < 3)
        {
            f.operators.mod_switch_inplace(ca);
        }
    }

    auto cb = f.encrypt(a);
    f.operators.multiply_plain_inplace(cb, plain_b);
    f.operators.add_plain_inplace(cb, ntt_b);
    f.operators.sub_plain_inplace(cb, plain_b);
    EXPECT_EQ(f.decrypt(cb), product(a, b));
}

TEST(BGVAddition, Host_Storage)
{
    Fixture f;
    const auto a = random_message(7);
    const auto b = random_message(8);
    const auto host = heongpu::ExecutionOptions().set_storage_type(
        heongpu::storage_type::host);

    heongpu::Plaintext<S> plain_a(f.context);
    f.encoder.encode(plain_a, a, host);
    heongpu::Plaintext<S> plain_b(f.context);
    f.encoder.encode(plain_b, b, host);
    auto ca = f.encryptor->encrypt(plain_a, host);
    auto cb = f.encryptor->encrypt(plain_b, host);

    auto sum = f.operators.add(ca, cb, host);
    auto with_plain = f.operators.multiply_plain(sum, plain_b, host);
    EXPECT_EQ(f.decrypt(with_plain), product(combine(a, b, 1), b));
}

TEST(BGVAddition, Levels_Must_Match)
{
    Fixture f;
    auto ca = f.encrypt(random_message(9));
    auto cb = f.encrypt(random_message(10));
    f.operators.mod_switch_inplace(cb);
    EXPECT_THROW(f.operators.add(ca, cb), heongpu::LevelMismatchError);
    EXPECT_THROW(f.operators.sub(ca, cb), heongpu::LevelMismatchError);
}
