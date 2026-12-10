// Copyright 2024-2026 Alişah Özcan
// Copyright 2026 enCRYPTON-Labs
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#include <heongpu/heongpu.hpp>
#include <gtest/gtest.h>
#include <random>
#include <vector>

// BGV rotations and key switching: rows by shifts with and without their own
// keys, columns, Galois elements, hoisted rotations, lower levels, host
// stored keys, sum_slots, inner_product and switch keys.

namespace
{
    constexpr auto S = heongpu::Scheme::BGV;
    constexpr uint64_t t = 786433;

    struct Party
    {
        Party(int degree, const std::vector<int>& q_bits,
              const std::vector<int>& p_bits)
            : degree(degree), context(make_context(degree, q_bits, p_bits)),
              keygen(context), secret_key(keygen.secret_key()),
              public_key(keygen.public_key(secret_key)), encoder(context),
              encryptor(context, public_key), decryptor(context, secret_key),
              operators(context, encoder)
        {
        }

        static heongpu::HEContext<S>
        make_context(int degree, const std::vector<int>& q_bits,
                     const std::vector<int>& p_bits)
        {
            auto context =
                heongpu::GenHEContext<S>(heongpu::sec_level_type::none);
            context->set_poly_modulus_degree(degree);
            context->set_coeff_modulus_bit_sizes(q_bits, p_bits);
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

        std::vector<uint64_t> random_message(unsigned seed) const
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

        int degree;
        heongpu::HEContext<S> context;
        heongpu::HEKeyGenerator<S> keygen;
        heongpu::Secretkey<S> secret_key;
        heongpu::Publickey<S> public_key;
        heongpu::HEEncoder<S> encoder;
        heongpu::HEEncryptor<S> encryptor;
        heongpu::HEDecryptor<S> decryptor;
        heongpu::HEArithmeticOperator<S> operators;
    };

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

    std::vector<uint64_t> swapped_rows(const std::vector<uint64_t>& message)
    {
        const int row = int(message.size()) / 2;
        std::vector<uint64_t> result(message.size());
        for (int i = 0; i < row; i++)
        {
            result[i] = message[i + row];
            result[i + row] = message[i];
        }
        return result;
    }
} // namespace

TEST(BGVRotation, Rows_And_Columns)
{
    struct Case
    {
        int degree;
        std::vector<int> q_bits;
        std::vector<int> p_bits;
    };
    for (const Case& c :
         std::vector<Case>{{4096, {36, 36}, {37}},
                           {8192, {54, 54, 54}, {55, 55}},
                           {16384, {54, 54, 54, 54, 55, 55, 55}, {55, 55, 55}}})
    {
        Party party(c.degree, c.q_bits, c.p_bits);
        // Keys of the power of two shifts up to 2^10.
        heongpu::Galoiskey<S> galois_key(party.context, 10);
        party.keygen.generate_galois_key(galois_key, party.secret_key);

        const auto message = party.random_message(c.degree);
        auto ciphertext = party.encrypt(message);
        for (int shift : {1, -1, 8, -32, 5, -13, 1000})
        {
            EXPECT_EQ(party.decrypt(party.operators.rotate_rows(
                          ciphertext, galois_key, shift)),
                      rotated_rows(message, shift))
                << "N = " << c.degree << ", shift " << shift;
        }
        EXPECT_EQ(party.decrypt(
                      party.operators.rotate_columns(ciphertext, galois_key)),
                  swapped_rows(message));

        // At a lower level, with a correction factor.
        party.operators.mod_switch_inplace(ciphertext);
        party.operators.rotate_rows_inplace(ciphertext, galois_key, 3);
        EXPECT_EQ(party.decrypt(ciphertext), rotated_rows(message, 3));
    }
}

TEST(BGVRotation, Custom_Shifts_And_Galois_Elements)
{
    Party party(8192, {54, 54, 54}, {55});
    std::vector<int> shifts = {-5, 3, 31};
    heongpu::Galoiskey<S> galois_key(party.context, shifts);
    party.keygen.generate_galois_key(galois_key, party.secret_key);

    const auto message = party.random_message(7);
    auto ciphertext = party.encrypt(message);
    for (int shift : shifts)
    {
        EXPECT_EQ(party.decrypt(party.operators.rotate_rows(ciphertext,
                                                            galois_key, shift)),
                  rotated_rows(message, shift));
    }

    // apply_galois with the element of a shift is the rotation.
    heongpu::Ciphertext<S> applied(party.context);
    party.operators.apply_galois(ciphertext, applied, galois_key,
                                 heongpu::steps_to_galois_elt(31, 8192, 3));
    EXPECT_EQ(party.decrypt(applied), rotated_rows(message, 31));

    EXPECT_THROW(party.operators.rotate_rows(ciphertext, galois_key, 7),
                 heongpu::KeyNotFoundError);
}

TEST(BGVRotation, Hoisted_Rotations)
{
    Party party(16384, {54, 54, 54, 54, 55}, {55, 55});
    heongpu::Galoiskey<S> galois_key(party.context);
    party.keygen.generate_galois_key(galois_key, party.secret_key);

    const auto message = party.random_message(9);
    auto ciphertext = party.encrypt(message);
    party.operators.mod_switch_inplace(ciphertext);

    const std::vector<int> shifts = {1, 2, 4, -8, 0, 6, 8192, -3};
    auto rotated =
        party.operators.rotate_rows_hoisted(ciphertext, galois_key, shifts);
    ASSERT_EQ(rotated.size(), shifts.size());
    for (size_t i = 0; i < shifts.size(); i++)
    {
        EXPECT_EQ(party.decrypt(rotated[i]),
                  rotated_rows(message, shifts[i] % 8192))
            << "shift " << shifts[i];
        EXPECT_EQ(rotated[i].correction_factor(),
                  ciphertext.correction_factor());
    }
}

TEST(BGVRotation, Host_Stored_Keys)
{
    Party party(8192, {54, 54, 54}, {55, 55});
    const auto host = heongpu::ExecutionOptions().set_storage_type(
        heongpu::storage_type::host);
    heongpu::Galoiskey<S> galois_key(party.context);
    party.keygen.generate_galois_key(galois_key, party.secret_key, host);
    heongpu::Relinkey<S> relin_key(party.context);
    party.keygen.generate_relin_key(relin_key, party.secret_key, host);

    const auto message = party.random_message(11);
    auto ciphertext = party.encrypt(message);
    EXPECT_EQ(
        party.decrypt(party.operators.rotate_rows(ciphertext, galois_key, -4)),
        rotated_rows(message, -4));
    EXPECT_EQ(
        party.decrypt(party.operators.rotate_columns(ciphertext, galois_key)),
        swapped_rows(message));

    auto square =
        party.operators.multiply_relinearize(ciphertext, ciphertext, relin_key);
    std::vector<uint64_t> expected(message.size());
    for (size_t i = 0; i < message.size(); i++)
    {
        expected[i] = message[i] * message[i] % t;
    }
    EXPECT_EQ(party.decrypt(square), expected);
}

TEST(BGVRotation, Sum_Slots_And_Inner_Product)
{
    Party party(4096, {50, 50, 50}, {51, 51});
    // sum_slots needs the steps up to row size / 2 = 2^10.
    heongpu::Galoiskey<S> galois_key(party.context, 10);
    party.keygen.generate_galois_key(galois_key, party.secret_key);
    auto relin_key = party.keygen.relin_key(party.secret_key);

    const auto a = party.random_message(13);
    const auto b = party.random_message(14);
    auto ca = party.encrypt(a);
    auto cb = party.encrypt(b);

    uint64_t sum = 0;
    uint64_t inner = 0;
    for (int i = 0; i < 4096; i++)
    {
        sum = (sum + a[i]) % t;
        inner = (inner + a[i] * b[i]) % t;
    }
    EXPECT_EQ(party.decrypt(party.operators.sum_slots(ca, galois_key)),
              std::vector<uint64_t>(4096, sum));
    EXPECT_EQ(party.decrypt(
                  party.operators.inner_product(ca, cb, relin_key, galois_key)),
              std::vector<uint64_t>(4096, inner));
}

TEST(BGVKeySwitch, Switch_To_Another_Secret_Key)
{
    Party party(8192, {54, 54, 54}, {55, 55});
    auto new_secret_key = party.keygen.secret_key();
    heongpu::Switchkey<S> switch_key(party.context);
    party.keygen.generate_switch_key(switch_key, new_secret_key,
                                     party.secret_key);
    heongpu::HEDecryptor<S> new_decryptor(party.context, new_secret_key);

    const auto message = party.random_message(15);
    auto ciphertext = party.encrypt(message);
    party.operators.mod_switch_inplace(ciphertext);

    heongpu::Ciphertext<S> switched(party.context);
    party.operators.keyswitch(ciphertext, switched, switch_key);
    std::vector<uint64_t> result;
    party.encoder.decode(result, new_decryptor.decrypt(switched));
    EXPECT_EQ(result, message);
    EXPECT_GT(new_decryptor.remainder_noise_budget(switched), 0);
}
