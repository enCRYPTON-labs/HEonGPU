// Copyright 2024-2026 Alişah Özcan
// Copyright 2026 enCRYPTON-Labs
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#include <heongpu/heongpu.hpp>
#include <gtest/gtest.h>
#include <cmath>
#include <functional>
#include <string>
#include <vector>

// Every gate of the BGV logic operator, on two ciphertexts and on a
// ciphertext and a plaintext, gives its truth table on the four combinations
// of input bits, at the top and at a lower level.

namespace
{
    constexpr heongpu::Scheme S = heongpu::Scheme::BGV;
    using Cipher = heongpu::Ciphertext<S>;
    using Plain = heongpu::Plaintext<S>;

    class BgvLogic : public ::testing::Test
    {
      protected:
        void SetUp() override
        {
            context = heongpu::GenHEContext<S>(heongpu::sec_level_type::none);
            context->set_poly_modulus_degree(8192);
            context->set_coeff_modulus_bit_sizes({50, 50, 50}, {51});
            context->set_plain_modulus(786433);
            context->generate();
            slot_count = 8192;

            heongpu::HEKeyGenerator<S> keygen(context);
            secret_key = std::make_unique<heongpu::Secretkey<S>>(context);
            keygen.generate_secret_key(*secret_key);
            public_key = std::make_unique<heongpu::Publickey<S>>(context);
            keygen.generate_public_key(*public_key, *secret_key);
            relin_key = std::make_unique<heongpu::Relinkey<S>>(context);
            keygen.generate_relin_key(*relin_key, *secret_key);

            encoder = std::make_unique<heongpu::HEEncoder<S>>(context);
            encryptor =
                std::make_unique<heongpu::HEEncryptor<S>>(context, *public_key);
            decryptor =
                std::make_unique<heongpu::HEDecryptor<S>>(context, *secret_key);
            operators = std::make_unique<heongpu::HELogicOperator<S>>(context,
                                                                      *encoder);
            arithmetic = std::make_unique<heongpu::HEArithmeticOperator<S>>(
                context, *encoder);

            for (int i = 0; i < slot_count; i++)
            {
                a.push_back(i % 2);
                b.push_back((i / 2) % 2);
            }
        }

        Plain encode(const std::vector<uint64_t>& values)
        {
            Plain plaintext(context);
            encoder->encode(plaintext, values);
            return plaintext;
        }

        Cipher encrypt(const std::vector<uint64_t>& values)
        {
            Plain plaintext = encode(values);
            Cipher ciphertext(context);
            encryptor->encrypt(ciphertext, plaintext);
            return ciphertext;
        }

        void check(const std::string& gate, const Cipher& ciphertext,
                   const std::function<int(int, int)>& expected)
        {
            Plain plaintext(context);
            decryptor->decrypt(plaintext, ciphertext);
            std::vector<uint64_t> result;
            encoder->decode(result, plaintext);
            for (int i = 0; i < slot_count; i++)
            {
                ASSERT_EQ(result[i], uint64_t(expected(a[i], b[i])))
                    << gate << ", slot " << i;
            }
        }

        heongpu::HEContext<S> context;
        int slot_count = 0;
        std::unique_ptr<heongpu::Secretkey<S>> secret_key;
        std::unique_ptr<heongpu::Publickey<S>> public_key;
        std::unique_ptr<heongpu::Relinkey<S>> relin_key;
        std::unique_ptr<heongpu::HEEncoder<S>> encoder;
        std::unique_ptr<heongpu::HEEncryptor<S>> encryptor;
        std::unique_ptr<heongpu::HEDecryptor<S>> decryptor;
        std::unique_ptr<heongpu::HELogicOperator<S>> operators;
        std::unique_ptr<heongpu::HEArithmeticOperator<S>> arithmetic;
        std::vector<uint64_t> a, b;
    };

    int and_(int x, int y)
    {
        return x & y;
    }
    int or_(int x, int y)
    {
        return x | y;
    }
    int xor_(int x, int y)
    {
        return x ^ y;
    }
    int nand_(int x, int y)
    {
        return 1 - (x & y);
    }
    int nor_(int x, int y)
    {
        return 1 - (x | y);
    }
    int xnor_(int x, int y)
    {
        return 1 - (x ^ y);
    }
} // namespace

TEST_F(BgvLogic, GatesOnTwoCiphertexts)
{
    Cipher x = encrypt(a);
    Cipher y = encrypt(b);
    auto& op = *operators;
    auto& rk = *relin_key;

    for (int level = 0; level < 2; level++)
    {
        Cipher output(context);
        op.AND(x, y, output, rk);
        check("AND", output, and_);
        op.OR(x, y, output, rk);
        check("OR", output, or_);
        op.XOR(x, y, output, rk);
        check("XOR", output, xor_);
        op.NAND(x, y, output, rk);
        check("NAND", output, nand_);
        op.NOR(x, y, output, rk);
        check("NOR", output, nor_);
        op.XNOR(x, y, output, rk);
        check("XNOR", output, xnor_);
        op.NOT(x, output);
        check("NOT", output, [](int x, int) { return 1 - x; });

        // Again one level lower, with another correction factor.
        arithmetic->mod_switch_inplace(x);
        arithmetic->mod_switch_inplace(y);
    }
}

TEST_F(BgvLogic, GatesOnACiphertextAndAPlaintext)
{
    Cipher x = encrypt(a);
    Plain y = encode(b);
    auto& op = *operators;

    Cipher output(context);
    op.AND(x, y, output);
    check("AND", output, and_);
    op.OR(x, y, output);
    check("OR", output, or_);
    op.XOR(x, y, output);
    check("XOR", output, xor_);
    op.NAND(x, y, output);
    check("NAND", output, nand_);
    op.NOR(x, y, output);
    check("NOR", output, nor_);
    op.XNOR(x, y, output);
    check("XNOR", output, xnor_);
}

TEST_F(BgvLogic, InPlaceGatesAndHostStorage)
{
    Cipher y = encrypt(b);
    Plain p = encode(b);
    auto& op = *operators;
    auto& rk = *relin_key;

    Cipher x = encrypt(a);
    op.OR_inplace(x, y, rk);
    check("OR_inplace", x, or_);
    x = encrypt(a);
    op.XOR_inplace(x, y, rk);
    check("XOR_inplace", x, xor_);
    x = encrypt(a);
    op.NOR_inplace(x, p);
    check("NOR_inplace", x, nor_);
    x = encrypt(a);
    op.XNOR_inplace(x, p);
    check("XNOR_inplace", x, xnor_);
    x = encrypt(a);
    op.NOT_inplace(x);
    check("NOT_inplace", x, [](int x, int) { return 1 - x; });

    const auto host = heongpu::ExecutionOptions().set_storage_type(
        heongpu::storage_type::host);
    x = encrypt(a);
    Cipher output(context);
    op.AND(x, y, output, rk, host);
    EXPECT_EQ(output.is_on_device(), heongpu::detail::objects_stay_on_device());
    check("AND on the host", output, and_);
}
