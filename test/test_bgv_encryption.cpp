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

// BGV public key encryption and decryption: ModDown of BGV with one and with
// several special primes, one and several Q primes, the ring sizes, a large
// plaintext modulus, host storage, serialization and the noise budget.

namespace
{
    constexpr auto S = heongpu::Scheme::BGV;

    struct Parameters
    {
        int degree;
        std::vector<int> q_bits;
        std::vector<int> p_bits;
        int plain_modulus;
    };

    heongpu::HEContext<S> make_context(const Parameters& parameters)
    {
        auto context = heongpu::GenHEContext<S>(heongpu::sec_level_type::none);
        context->set_poly_modulus_degree(parameters.degree);
        context->set_coeff_modulus_bit_sizes(parameters.q_bits,
                                             parameters.p_bits);
        context->set_plain_modulus(parameters.plain_modulus);
        context->generate();
        return context;
    }

    std::vector<uint64_t> random_message(int size, uint64_t plain_modulus,
                                         unsigned seed)
    {
        std::mt19937 gen(seed);
        std::uniform_int_distribution<uint64_t> dis(0, plain_modulus - 1);
        std::vector<uint64_t> message(size);
        for (auto& value : message)
        {
            value = dis(gen);
        }
        return message;
    }

    struct Party
    {
        explicit Party(const Parameters& parameters)
            : context(make_context(parameters)), keygen(context),
              secret_key(context), public_key(context), encoder(context)
        {
            keygen.generate_secret_key(secret_key);
            keygen.generate_public_key(public_key, secret_key);
        }

        heongpu::HEContext<S> context;
        heongpu::HEKeyGenerator<S> keygen;
        heongpu::Secretkey<S> secret_key;
        heongpu::Publickey<S> public_key;
        heongpu::HEEncoder<S> encoder;
    };
} // namespace

TEST(BGVEncryption, Encrypt_Decrypt)
{
    const std::vector<Parameters> cases = {
        {4096, {36, 36}, {37}, 786433},
        {4096, {50}, {51}, 786433},
        {4096, {36, 36}, {37}, 1073692673},
        {8192, {54, 54, 54}, {55, 55}, 786433},
        {16384, {54, 54, 54, 54, 55, 55, 55}, {55, 55, 55}, 786433},
        {32768,
         {58, 58, 58, 58, 58, 58, 58, 58, 58, 58, 58, 58, 58, 58},
         {59, 59, 59, 59},
         786433},
        {65536,
         {58, 58, 58, 58, 58, 58, 58, 58, 58, 58, 58, 58, 58, 58},
         {59, 59, 59, 59, 59, 59, 59},
         786433},
    };

    unsigned seed = 1;
    for (const Parameters& parameters : cases)
    {
        Party party(parameters);
        heongpu::HEEncryptor<S> encryptor(party.context, party.public_key);
        heongpu::HEDecryptor<S> decryptor(party.context, party.secret_key);

        const std::vector<uint64_t> message =
            random_message(parameters.degree, parameters.plain_modulus, seed++);
        heongpu::Plaintext<S> plaintext(party.context);
        party.encoder.encode(plaintext, message);

        heongpu::Ciphertext<S> ciphertext(party.context);
        encryptor.encrypt(ciphertext, plaintext);
        EXPECT_EQ(ciphertext.size(), 2);
        EXPECT_EQ(ciphertext.depth(), 0);
        EXPECT_EQ(ciphertext.level(), int(parameters.q_bits.size()) - 1);
        EXPECT_EQ(ciphertext.correction_factor(), 1u);
        EXPECT_TRUE(ciphertext.in_ntt_domain());

        heongpu::Plaintext<S> decrypted(party.context);
        decryptor.decrypt(decrypted, ciphertext);
        std::vector<uint64_t> result;
        party.encoder.decode(result, decrypted);
        EXPECT_EQ(result, message)
            << "N = " << parameters.degree << ", " << parameters.q_bits.size()
            << " Q primes, " << parameters.p_bits.size()
            << " P primes, t = " << parameters.plain_modulus;

        // A fresh ciphertext keeps most of its noise budget.
        const int budget = decryptor.remainder_noise_budget(ciphertext);
        int q_bits = 0;
        for (int bits : parameters.q_bits)
        {
            q_bits += bits;
        }
        EXPECT_GT(budget, 0);
        EXPECT_LT(budget, q_bits);
    }
}

TEST(BGVEncryption, Value_Returning_Functions_And_Host_Storage)
{
    Party party({8192, {54, 54, 54}, {55, 55}, 786433});
    heongpu::HEEncryptor<S> encryptor(party.context, party.public_key);
    heongpu::HEDecryptor<S> decryptor(party.context, party.secret_key);

    const std::vector<uint64_t> message = random_message(8192, 786433, 11);
    const auto host = heongpu::ExecutionOptions().set_storage_type(
        heongpu::storage_type::host);

    heongpu::Plaintext<S> plaintext(party.context);
    party.encoder.encode(plaintext, message, host);
    heongpu::Ciphertext<S> ciphertext = encryptor.encrypt(plaintext, host);
    EXPECT_EQ(ciphertext.is_on_device(),
              heongpu::detail::objects_stay_on_device());

    heongpu::Plaintext<S> decrypted = decryptor.decrypt(ciphertext);
    std::vector<uint64_t> result;
    party.encoder.decode(result, decrypted);
    EXPECT_EQ(result, message);
}

TEST(BGVEncryption, Ciphertext_Serialization_And_To_String)
{
    Party party({4096, {36, 36}, {37}, 786433});
    heongpu::HEEncryptor<S> encryptor(party.context, party.public_key);
    heongpu::HEDecryptor<S> decryptor(party.context, party.secret_key);

    const std::vector<uint64_t> message = random_message(4096, 786433, 21);
    heongpu::Plaintext<S> plaintext(party.context);
    party.encoder.encode(plaintext, message);
    heongpu::Ciphertext<S> ciphertext = encryptor.encrypt(plaintext);

    EXPECT_EQ(ciphertext.to_string(),
              "Ciphertext<BGV>(N=4096, size=2, level=1, depth=0, correction "
              "factor=1, NTT domain, device)");

    std::stringstream stream;
    ciphertext.save(stream);
    heongpu::Ciphertext<S> loaded(party.context);
    loaded.load(stream);
    EXPECT_EQ(loaded.correction_factor(), 1u);
    EXPECT_EQ(loaded.depth(), 0);
    EXPECT_EQ(loaded.to_string(), ciphertext.to_string());

    // A generated ciphertext is not overwritten.
    std::stringstream again;
    ciphertext.save(again);
    EXPECT_THROW(loaded.load(again), std::runtime_error);

    heongpu::Plaintext<S> decrypted = decryptor.decrypt(loaded);
    std::vector<uint64_t> result;
    party.encoder.decode(result, decrypted);
    EXPECT_EQ(result, message);
}

TEST(BGVEncryption, Objects_Of_Another_Context_Are_Rejected)
{
    Party party({4096, {36, 36}, {37}, 786433});
    Party other({4096, {36, 36}, {37}, 1032193});
    heongpu::HEEncryptor<S> encryptor(party.context, party.public_key);
    heongpu::HEDecryptor<S> other_decryptor(other.context, other.secret_key);

    heongpu::Plaintext<S> plaintext(party.context);
    party.encoder.encode(plaintext, random_message(4096, 786433, 31));
    heongpu::Ciphertext<S> ciphertext = encryptor.encrypt(plaintext);
    EXPECT_THROW(other_decryptor.decrypt(ciphertext),
                 heongpu::ContextMismatchError);
}
