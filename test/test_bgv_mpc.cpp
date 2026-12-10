// Copyright 2024-2026 Alişah Özcan
// Copyright 2026 enCRYPTON-Labs
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#include <heongpu/heongpu.hpp>
#include <gtest/gtest.h>
#include <memory>
#include <random>
#include <vector>

// BGV multiparty computation of three parties: the collective public,
// relinearization and Galois keys, multiplications and rotations with them at
// lower levels, decryption from partial decryptions, and the collective
// bootstrapping that brings a ciphertext of the lowest level back to the top.

namespace
{
    constexpr auto S = heongpu::Scheme::BGV;
    constexpr int parties = 3;
    constexpr int degree = 8192;
    constexpr uint64_t t = 786433;

    struct Fixture
    {
        Fixture()
        {
            auto p = heongpu::GenHEContext<S>(heongpu::sec_level_type::none);
            p->set_poly_modulus_degree(degree);
            p->set_coeff_modulus_bit_sizes({45, 42, 42, 42}, {46, 46});
            p->set_plain_modulus(t);
            p->generate();
            context = p;

            for (int i = 0; i < parties; i++)
            {
                heongpu::HEKeyGenerator<S> keygen(context);
                secret_keys.push_back(
                    std::make_unique<heongpu::Secretkey<S>>(context));
                keygen.generate_secret_key(*secret_keys[i]);
                managers.push_back(
                    std::make_unique<heongpu::HEMultiPartyManager<S>>(context));
            }

            heongpu::RNGSeed common_seed;
            std::vector<int> shifts = {1, -2};
            std::vector<heongpu::MultipartyPublickey<S>> public_key_shares;
            std::vector<heongpu::MultipartyRelinkey<S>> relin_key_inits;
            std::vector<heongpu::MultipartyGaloiskey<S>> galois_key_shares;
            for (int i = 0; i < parties; i++)
            {
                heongpu::MultipartyPublickey<S> public_key_share(context,
                                                                 common_seed);
                managers[i]->generate_public_key_share(public_key_share,
                                                       *secret_keys[i]);
                public_key_shares.push_back(public_key_share);

                heongpu::MultipartyRelinkey<S> relin_key_init(context,
                                                              common_seed);
                managers[i]->generate_relin_key_init(relin_key_init,
                                                     *secret_keys[i]);
                relin_key_inits.push_back(relin_key_init);

                heongpu::MultipartyGaloiskey<S> galois_key_share(
                    context, shifts, common_seed);
                managers[i]->generate_galois_key_share(galois_key_share,
                                                       *secret_keys[i]);
                galois_key_shares.push_back(galois_key_share);
            }

            auto& server = *managers[0];
            public_key = std::make_unique<heongpu::Publickey<S>>(context);
            server.assemble_public_key_share(public_key_shares, *public_key);

            heongpu::MultipartyRelinkey<S> common_relin_key_init(context,
                                                                 common_seed);
            server.assemble_relin_key_init(relin_key_inits,
                                           common_relin_key_init);
            std::vector<heongpu::MultipartyRelinkey<S>> relin_key_shares;
            for (int i = 0; i < parties; i++)
            {
                heongpu::MultipartyRelinkey<S> relin_key_share(context,
                                                               common_seed);
                managers[i]->generate_relin_key_share(
                    common_relin_key_init, relin_key_share, *secret_keys[i]);
                relin_key_shares.push_back(relin_key_share);
            }
            relin_key = std::make_unique<heongpu::Relinkey<S>>(context);
            server.assemble_relin_key_share(relin_key_shares,
                                            common_relin_key_init, *relin_key);

            galois_key =
                std::make_unique<heongpu::Galoiskey<S>>(context, shifts);
            server.assemble_galois_key_share(galois_key_shares, *galois_key);

            encoder = std::make_unique<heongpu::HEEncoder<S>>(context);
            encryptor =
                std::make_unique<heongpu::HEEncryptor<S>>(context, *public_key);
            operators = std::make_unique<heongpu::HEArithmeticOperator<S>>(
                context, *encoder);
        }

        heongpu::Ciphertext<S> encrypt(const std::vector<uint64_t>& message)
        {
            heongpu::Plaintext<S> plaintext(context);
            encoder->encode(plaintext, message);
            return encryptor->encrypt(plaintext);
        }

        std::vector<uint64_t> decrypt(const heongpu::Ciphertext<S>& ciphertext)
        {
            std::vector<heongpu::Ciphertext<S>> partials;
            for (int i = 0; i < parties; i++)
            {
                heongpu::Ciphertext<S> partial(context);
                managers[i]->decrypt_partial(ciphertext, *secret_keys[i],
                                             partial);
                partials.push_back(partial);
            }
            heongpu::Plaintext<S> plaintext(context);
            managers[0]->decrypt(partials, plaintext);
            std::vector<uint64_t> result;
            encoder->decode(result, plaintext);
            return result;
        }

        heongpu::Ciphertext<S> bootstrap(const heongpu::Ciphertext<S>& input)
        {
            heongpu::RNGSeed seed;
            std::vector<heongpu::Ciphertext<S>> shares;
            for (int i = 0; i < parties; i++)
            {
                heongpu::Ciphertext<S> share(context);
                managers[i]->distributed_bootstrapping_participant(
                    input, share, *secret_keys[i], seed);
                shares.push_back(share);
            }
            heongpu::Ciphertext<S> output(context);
            managers[0]->distributed_bootstrapping_coordinator(shares, input,
                                                               output, seed);
            return output;
        }

        heongpu::HEContext<S> context;
        std::vector<std::unique_ptr<heongpu::Secretkey<S>>> secret_keys;
        std::vector<std::unique_ptr<heongpu::HEMultiPartyManager<S>>> managers;
        std::unique_ptr<heongpu::Publickey<S>> public_key;
        std::unique_ptr<heongpu::Relinkey<S>> relin_key;
        std::unique_ptr<heongpu::Galoiskey<S>> galois_key;
        std::unique_ptr<heongpu::HEEncoder<S>> encoder;
        std::unique_ptr<heongpu::HEEncryptor<S>> encryptor;
        std::unique_ptr<heongpu::HEArithmeticOperator<S>> operators;
    };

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

    std::vector<uint64_t> product(const std::vector<uint64_t>& a,
                                  const std::vector<uint64_t>& b)
    {
        std::vector<uint64_t> result(a.size());
        for (size_t i = 0; i < a.size(); i++)
        {
            result[i] = a[i] * b[i] % t;
        }
        return result;
    }

    // Slot i of each row gets slot i + shift of the row.
    std::vector<uint64_t> rotated_rows(const std::vector<uint64_t>& message,
                                       int shift)
    {
        const int row = int(message.size()) / 2;
        std::vector<uint64_t> result(message.size());
        for (int i = 0; i < row; i++)
        {
            const int source = (((i + shift) % row) + row) % row;
            result[i] = message[source];
            result[i + row] = message[source + row];
        }
        return result;
    }
} // namespace

TEST(BGVMpc, Collective_Keys_And_Decryption)
{
    Fixture f;
    const auto a = random_message(1);
    const auto b = random_message(2);
    auto ca = f.encrypt(a);
    auto cb = f.encrypt(b);
    EXPECT_EQ(f.decrypt(ca), a);

    // A product with the collective relinearization key, at a lower level
    // and with a correction factor, and a rotation of it.
    auto prod =
        f.operators->multiply_relinearize_mod_switch(ca, cb, *f.relin_key);
    ASSERT_EQ(prod.depth(), 1);
    EXPECT_EQ(f.decrypt(prod), product(a, b));

    f.operators->rotate_rows_inplace(prod, *f.galois_key, -2);
    EXPECT_EQ(f.decrypt(prod), rotated_rows(product(a, b), -2));
}

TEST(BGVMpc, Collective_Bootstrapping)
{
    Fixture f;
    const auto a = random_message(3);
    const auto b = random_message(4);
    auto ca = f.encrypt(a);
    auto cb = f.encrypt(b);

    // Down to the lowest level.
    auto low =
        f.operators->multiply_relinearize_mod_switch(ca, cb, *f.relin_key);
    f.operators->mod_switch_inplace(low);
    f.operators->mod_switch_inplace(low);
    ASSERT_EQ(low.level(), 0);
    const auto expected = product(a, b);

    auto refreshed = f.bootstrap(low);
    EXPECT_EQ(refreshed.depth(), 0);
    EXPECT_EQ(refreshed.correction_factor(), low.correction_factor());
    EXPECT_EQ(f.decrypt(refreshed), expected);

    // The refreshed ciphertext has the noise of a fresh one: it multiplies
    // through all levels again.
    auto result = refreshed;
    auto expected_result = expected;
    for (int level = 0; level < 3; level++)
    {
        auto factor = random_message(10 + level);
        auto cf = f.encrypt(factor);
        heongpu::Ciphertext<S> cf_low(f.context);
        f.operators->mod_switch_to(cf, cf_low, result.depth());
        result = f.operators->multiply_relinearize_mod_switch(result, cf_low,
                                                              *f.relin_key);
        expected_result = product(expected_result, factor);
    }
    EXPECT_EQ(f.decrypt(result), expected_result);
}
