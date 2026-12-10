// Copyright 2024-2026 Alişah Özcan
// Copyright 2026 enCRYPTON-Labs
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#include <heongpu/heongpu.hpp>
#include <gtest/gtest.h>
#include <algorithm>
#include <sstream>
#include <string>
#include <vector>

// The BGV context: its parameters, the checks of the plaintext modulus, its
// identity and its serialization.

namespace
{
    constexpr auto S = heongpu::Scheme::BGV;
    constexpr int degree = 4096;
    constexpr int plain_modulus = 1032193; // 1 mod 2 * 4096

    std::string hex(uint64_t value)
    {
        std::ostringstream stream;
        stream << std::hex << value;
        return stream.str();
    }

    heongpu::HEContext<S> make_context(const std::vector<int>& q_bits,
                                       const std::vector<int>& p_bits,
                                       int t = plain_modulus)
    {
        auto context = heongpu::GenHEContext<S>(heongpu::sec_level_type::none);
        context->set_poly_modulus_degree(degree);
        context->set_coeff_modulus_bit_sizes(q_bits, p_bits);
        context->set_plain_modulus(t);
        context->generate();
        return context;
    }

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
} // namespace

TEST(BGVContext, Parameters)
{
    auto context = make_context({36, 36, 36}, {37, 37});
    EXPECT_EQ(context->get_poly_modulus_degree(), degree);
    EXPECT_EQ(context->get_log_poly_modulus_degree(), 12);
    EXPECT_EQ(context->get_ciphertext_modulus_count(), 3);
    EXPECT_EQ(context->get_key_modulus_count(), 5);
    EXPECT_EQ(context->get_plain_modulus().value, Data64(plain_modulus));
    EXPECT_EQ(context->get_key_modulus().size(), 5u);
    EXPECT_NE(context->context_id(), 0u);
}

TEST(BGVContext, Default_Moduli)
{
    for (int log_degree = 12; log_degree <= 16; log_degree++)
    {
        const int n = 1 << log_degree;
        auto context = heongpu::GenHEContext<S>();
        context->set_poly_modulus_degree(n);
        context->set_coeff_modulus_default_values(1);
        context->set_plain_modulus(786433); // 1 mod 2 * 2^16
        context->generate();
        EXPECT_EQ(context->get_poly_modulus_degree(), n);
        EXPECT_EQ(context->get_key_modulus_count(),
                  context->get_ciphertext_modulus_count() + 1);
    }
}

TEST(BGVContext, To_String_And_Print_Parameters)
{
    auto context = make_context({36, 36}, {37});
    EXPECT_EQ(context->to_string(),
              "HEContext<BGV>(N=4096, Q=36+36 bits, P=37 bits, t=1032193, "
              "security=none, id=0x" +
                  hex(context->context_id()) + ")");

    std::ostringstream streamed;
    streamed << context;
    EXPECT_EQ(streamed.str(), context->to_string());

    std::ostringstream stream;
    context->print_parameters(stream);
    EXPECT_EQ(stream.str(),
              "==== HEonGPU a GPU Based Homomorphic Encryption Library ====\n"
              "\n"
              "Encryption parameters:\n"
              "-->   scheme: BGV\n"
              "-->   poly_modulus_degree: 4096\n"
              "-->   Q_tilda size: Q( 36 + 36 ) + P( 37 ) bits\n"
              "-->   plain_modulus: 1032193\n"
              "\n");

    auto not_generated = heongpu::GenHEContext<S>();
    EXPECT_EQ(not_generated->to_string(), "HEContext<BGV>(not generated)");
    heongpu::HEContext<S> null_context;
    std::ostringstream null_stream;
    null_stream << null_context;
    EXPECT_EQ(null_stream.str(), "HEContext<BGV>(null)");
}

TEST(BGVContext, Plain_Modulus_Checks)
{
    // Not a prime.
    std::string message = message_of(
        [] {
            make_context({36, 36}, {37}, 1032195);
        });
    EXPECT_NE(message.find("Invalid plain modulus 1032195"), std::string::npos)
        << message;

    // A prime that is not 1 mod 2N.
    message = message_of([] { make_context({36, 36}, {37}, 65521); });
    EXPECT_NE(message.find("t = 1 mod 8192"), std::string::npos) << message;

    // A prime that is 1 mod 2N but not smaller than the smallest prime.
    auto reference = make_context({30, 30}, {31});
    std::vector<Modulus64> primes = reference->get_key_modulus();
    const Data64 smallest =
        std::min_element(primes.begin(), primes.end(),
                         [](const Modulus64& a, const Modulus64& b)
                         { return a.value < b.value; })
            ->value;
    message = message_of([&] { make_context({30, 30}, {31}, int(smallest)); });
    EXPECT_NE(message.find("smaller than every prime of Q and P"),
              std::string::npos)
        << message;
}

TEST(BGVContext, Identity)
{
    auto context = make_context({36, 36}, {37});
    auto same = make_context({36, 36}, {37});
    EXPECT_EQ(context->context_id(), same->context_id());

    auto other_t = make_context({36, 36}, {37}, 786433);
    EXPECT_NE(context->context_id(), other_t->context_id());

    // A BFV context with the same parameters has another identity.
    auto bfv = heongpu::GenHEContext<heongpu::Scheme::BFV>(
        heongpu::sec_level_type::none);
    bfv->set_poly_modulus_degree(degree);
    bfv->set_coeff_modulus_bit_sizes({36, 36}, {37});
    bfv->set_plain_modulus(plain_modulus);
    bfv->generate();
    EXPECT_NE(context->context_id(), bfv->context_id());
}

TEST(BGVContext, Save_And_Load)
{
    auto context = make_context({36, 36, 36}, {37, 37});
    std::stringstream stream;
    context->save(stream);

    auto loaded = heongpu::GenHEContext<S>();
    loaded->load(stream);
    EXPECT_EQ(loaded->context_id(), context->context_id());
    EXPECT_EQ(loaded->to_string(), context->to_string());
    EXPECT_EQ(loaded->get_plain_modulus().value, Data64(plain_modulus));
}

TEST(BGVContext, Load_Rejects_A_Context_Of_Another_Scheme)
{
    auto bfv = heongpu::GenHEContext<heongpu::Scheme::BFV>(
        heongpu::sec_level_type::none);
    bfv->set_poly_modulus_degree(degree);
    bfv->set_coeff_modulus_bit_sizes({36, 36}, {37});
    bfv->set_plain_modulus(plain_modulus);
    bfv->generate();
    std::stringstream stream;
    bfv->save(stream);

    auto loaded = heongpu::GenHEContext<S>();
    EXPECT_THROW(loaded->load(stream), heongpu::SerializationError);
}
