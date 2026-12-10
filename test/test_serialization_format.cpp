// Copyright 2024-2026 Alişah Özcan
// Copyright 2026 enCRYPTON-Labs
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#include <heongpu/heongpu.hpp>
#include <heongpu/util/serialization_payload.cuh>
#include <gtest/gtest.h>
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

// The rotation is rotate for CKKS and rotate_rows for BFV.
template <heongpu::Scheme S>
static void rotate(heongpu::HEArithmeticOperator<S>& operators,
                   heongpu::Ciphertext<S>& input,
                   heongpu::Ciphertext<S>& output, heongpu::Galoiskey<S>& key,
                   int shift)
{
    if constexpr (S == heongpu::Scheme::CKKS)
    {
        operators.rotate(input, output, key, shift);
    }
    else
    {
        operators.rotate_rows(input, output, key, shift);
    }
}

// The serialization_format::v2 header and the compatibility with the format
// v1.

namespace
{
    constexpr int degree = 4096;
    constexpr size_t header_size = 16;

    template <typename T>
    std::string save(const T& object, heongpu::serialization_format format =
                                          heongpu::serialization_format::v2)
    {
        std::stringstream stream;
        object.save(stream, format);
        return stream.str();
    }

    template <typename T> void load(T& object, const std::string& binary)
    {
        std::stringstream stream(binary);
        object.load(stream);
    }

    uint64_t read_id(const std::string& binary)
    {
        uint64_t id = 0;
        for (int i = 0; i < 8; i++)
        {
            id |= uint64_t(static_cast<unsigned char>(binary[8 + i]))
                  << (8 * i);
        }
        return id;
    }

    template <heongpu::Scheme S> heongpu::HEContext<S> make_context(int set)
    {
        auto context = heongpu::GenHEContext<S>(heongpu::sec_level_type::none);
        context->set_poly_modulus_degree(degree);
        if constexpr (S == heongpu::Scheme::CKKS)
        {
            context->set_coeff_modulus_bit_sizes(
                set == 0 ? std::vector<int>{40, 30, 30}
                         : std::vector<int>{40, 31, 31},
                {40});
        }
        else
        {
            context->set_coeff_modulus_bit_sizes(
                set == 0 ? std::vector<int>{36, 36} : std::vector<int>{35, 35},
                {37});
            context->set_plain_modulus(1032193);
        }
        context->generate();
        return context;
    }

    template <heongpu::Scheme S> struct Party
    {
        explicit Party(heongpu::HEContext<S> context_)
            : context(context_), encoder(context), operators(context, encoder)
        {
            heongpu::HEKeyGenerator<S> generator(context);
            secret_key = heongpu::Secretkey<S>(context);
            generator.generate_secret_key(secret_key);
            public_key = heongpu::Publickey<S>(context);
            generator.generate_public_key(public_key, secret_key);
            relin_key = heongpu::Relinkey<S>(context);
            generator.generate_relin_key(relin_key, secret_key);
            galois_key = heongpu::Galoiskey<S>(context);
            generator.generate_galois_key(galois_key, secret_key);
            switch_key = heongpu::Switchkey<S>(context);
            heongpu::Secretkey<S> other_key(context);
            generator.generate_secret_key(other_key);
            generator.generate_switch_key(switch_key, other_key, secret_key);
        }

        std::vector<uint64_t> values() const
        {
            return std::vector<uint64_t>(degree, 7);
        }

        heongpu::Plaintext<S> encode()
        {
            heongpu::Plaintext<S> plaintext(context);
            if constexpr (S == heongpu::Scheme::CKKS)
            {
                encoder.encode(plaintext, std::vector<double>(degree / 2, 0.25),
                               pow(2.0, 30));
            }
            else
            {
                encoder.encode(plaintext, values());
            }
            return plaintext;
        }

        heongpu::Ciphertext<S> encrypt()
        {
            auto plaintext = encode();
            heongpu::HEEncryptor<S> encryptor(context, public_key);
            heongpu::Ciphertext<S> ciphertext(context);
            encryptor.encrypt(ciphertext, plaintext);
            return ciphertext;
        }

        // Decrypts and checks the value written by encrypt().
        bool decrypts_correctly(heongpu::Ciphertext<S>& ciphertext)
        {
            heongpu::HEDecryptor<S> decryptor(context, secret_key);
            heongpu::Plaintext<S> plaintext(context);
            decryptor.decrypt(plaintext, ciphertext);
            if constexpr (S == heongpu::Scheme::CKKS)
            {
                std::vector<double> result;
                encoder.decode(result, plaintext);
                for (double value : result)
                {
                    if (std::fabs(value - 0.25) > 1e-3)
                    {
                        return false;
                    }
                }
                return true;
            }
            else
            {
                std::vector<uint64_t> result;
                encoder.decode(result, plaintext);
                return result == values();
            }
        }

        heongpu::HEContext<S> context;
        heongpu::HEEncoder<S> encoder;
        heongpu::HEArithmeticOperator<S> operators;
        heongpu::Secretkey<S> secret_key;
        heongpu::Publickey<S> public_key;
        heongpu::Relinkey<S> relin_key;
        heongpu::Galoiskey<S> galois_key;
        heongpu::Switchkey<S> switch_key;
    };

    template <typename T> class SerializationFormat : public ::testing::Test
    {
      protected:
        static constexpr heongpu::Scheme S = T::value;
        static constexpr heongpu::scheme_type scheme_id =
            S == heongpu::Scheme::CKKS  ? heongpu::scheme_type::ckks
            : S == heongpu::Scheme::BFV ? heongpu::scheme_type::bfv
                                        : heongpu::scheme_type::bgv;
        Party<S> a{make_context<S>(0)};

        // Checks the v2 header.
        template <typename O>
        void expect_formats(const O& object, uint8_t object_type,
                            uint64_t context_id)
        {
            const std::string v2 = save(object);
            ASSERT_GT(v2.size(), header_size);
            EXPECT_EQ(v2.substr(0, 4), "HEGP");
            EXPECT_EQ(static_cast<unsigned char>(v2[4]), 2);
            EXPECT_EQ(static_cast<unsigned char>(v2[5]), 0);
            EXPECT_EQ(static_cast<unsigned char>(v2[6]), object_type);
            EXPECT_EQ(static_cast<unsigned char>(v2[7]),
                      static_cast<unsigned char>(scheme_id));
            EXPECT_EQ(read_id(v2), context_id);
        }
    };

    template <heongpu::Scheme V>
    using SchemeValue = std::integral_constant<heongpu::Scheme, V>;
    using Schemes = ::testing::Types<SchemeValue<heongpu::Scheme::CKKS>,
                                     SchemeValue<heongpu::Scheme::BFV>,
                                     SchemeValue<heongpu::Scheme::BGV>>;
} // namespace

TYPED_TEST_SUITE(SerializationFormat, Schemes);

namespace
{
    std::vector<Data64> device_values(const heongpu::DeviceVector<Data64>& v)
    {
        std::vector<Data64> values(v.size());
        EXPECT_EQ(cudaMemcpy(values.data(), v.data(), v.size() * sizeof(Data64),
                             cudaMemcpyDeviceToHost),
                  cudaSuccess);
        return values;
    }
} // namespace

// A payload passes through host memory in chunks; the data is the same for
// every chunk size.
TEST(SerializationPayload, Chunks_Give_The_Same_Data)
{
    std::vector<Data64> values(1000);
    std::iota(values.begin(), values.end(), Data64(1) << 40);
    const std::string expected(reinterpret_cast<const char*>(values.data()),
                               values.size() * sizeof(Data64));
    heongpu::DeviceVector<Data64> device(values);
    for (std::size_t chunk : {1, 7, 1000, 4096})
    {
        for (bool sensitive : {false, true})
        {
            std::stringstream out;
            heongpu::detail::write_device_payload(
                out, device.data(), values.size(), device.stream(), sensitive,
                chunk);
            EXPECT_EQ(out.str(), expected) << "chunk " << chunk;

            heongpu::DeviceVector<Data64> loaded(values.size());
            std::stringstream in(expected);
            heongpu::detail::read_device_payload(in, loaded.data(),
                                                 values.size(), loaded.stream(),
                                                 sensitive, chunk);
            EXPECT_TRUE(in) << "chunk " << chunk;
            EXPECT_EQ(device_values(loaded), values) << "chunk " << chunk;
        }
    }
}

// Reading a truncated payload fails the stream and copies the values that
// were read; the value read in part is not checked.
TEST(SerializationPayload, Truncated_Payload_Copies_The_Values_Read)
{
    std::vector<Data64> values(100);
    std::iota(values.begin(), values.end(), Data64(1));
    const std::string truncated(reinterpret_cast<const char*>(values.data()),
                                50 * sizeof(Data64) + 3);
    heongpu::DeviceVector<Data64> loaded(std::vector<Data64>(100, 0));
    std::stringstream in(truncated);
    heongpu::detail::read_device_payload(in, loaded.data(), values.size(),
                                         loaded.stream(), false, 7);
    EXPECT_FALSE(in);
    std::vector<Data64> result = device_values(loaded);
    std::vector<Data64> expected(values.begin(), values.begin() + 50);
    expected.resize(100, 0);
    result[50] = expected[50];
    EXPECT_EQ(result, expected);
}

TYPED_TEST(SerializationFormat, Every_Object_Has_A_Header_Before_The_V1_Data)
{
    auto& a = this->a;
    const uint64_t id = a.context->context_id();
    this->expect_formats(*a.context, 1, id);
    this->expect_formats(a.secret_key, 2, id);
    this->expect_formats(a.public_key, 3, id);
    this->expect_formats(a.relin_key, 4, id);
    this->expect_formats(a.galois_key, 5, id);
    this->expect_formats(a.switch_key, 6, id);
    this->expect_formats(a.encode(), 7, id);
    this->expect_formats(a.encrypt(), 8, id);
}

TYPED_TEST(SerializationFormat, V1_And_V2_Data_Load)
{
    constexpr auto S = TestFixture::S;
    auto& a = this->a;
    auto ciphertext = a.encrypt();
    // The format v1 is the v2 data without its header.
    for (std::size_t header : {header_size, std::size_t(0)})
    {
        heongpu::Ciphertext<S> loaded;
        load(loaded, save(ciphertext).substr(header));
        EXPECT_TRUE(a.decrypts_correctly(loaded));

        heongpu::Ciphertext<S> bound(a.context);
        load(bound, save(ciphertext).substr(header));
        EXPECT_TRUE(a.decrypts_correctly(bound));

        auto context = heongpu::GenHEContext<S>();
        load(*context, save(*a.context).substr(header));
        EXPECT_EQ(context->context_id(), a.context->context_id());
    }
}

// A loaded object saves the same data as the object it was saved from. Galois
// keys write their elements in the order of a hash map, which can change on
// loading; Loaded_Keys_Give_The_Same_Results checks them.
TYPED_TEST(SerializationFormat, Loaded_Objects_Save_The_Same_Data)
{
    auto& a = this->a;
    auto expect_same_data = [](const auto& object)
    {
        const std::string saved = save(object);
        std::decay_t<decltype(object)> loaded;
        load(loaded, saved);
        const std::string again = save(loaded);
        const auto difference = std::mismatch(saved.begin(), saved.end(),
                                              again.begin(), again.end())
                                    .first -
                                saved.begin();
        EXPECT_TRUE(again == saved)
            << "object type " << int(saved[6]) << ": " << again.size()
            << " bytes instead of " << saved.size()
            << ", first difference at byte " << difference;
    };
    expect_same_data(a.secret_key);
    expect_same_data(a.public_key);
    expect_same_data(a.relin_key);
    expect_same_data(a.switch_key);
    expect_same_data(a.encode());
    expect_same_data(a.encrypt());
}

TYPED_TEST(SerializationFormat, Serializer_Keeps_The_Context)
{
    constexpr auto S = TestFixture::S;
    Party<S> b{make_context<S>(1)};
    auto buffer = heongpu::serializer::serialize(this->a.encrypt());
    auto loaded =
        heongpu::serializer::deserialize<heongpu::Ciphertext<S>>(buffer);
    EXPECT_TRUE(this->a.decrypts_correctly(loaded));

    heongpu::HEDecryptor<S> decryptor(b.context, b.secret_key);
    heongpu::Plaintext<S> plaintext(b.context);
    EXPECT_THROW(decryptor.decrypt(plaintext, loaded),
                 heongpu::ContextMismatchError);
}

TYPED_TEST(SerializationFormat, Invalid_Headers_Are_Rejected)
{
    constexpr auto S = TestFixture::S;
    const std::string binary = save(this->a.encrypt());
    auto expect_rejected = [&](std::string data)
    {
        heongpu::Ciphertext<S> loaded;
        EXPECT_THROW(load(loaded, data), heongpu::SerializationError);
    };

    std::string magic = binary;
    magic[3] = 'X';
    expect_rejected(magic);

    std::string version = binary;
    version[4] = 3;
    expect_rejected(version);

    expect_rejected(binary.substr(0, 10));

    // A plaintext is not a ciphertext.
    expect_rejected(save(this->a.encode()));

    // The scheme of the header must match.
    std::string other_scheme = binary;
    other_scheme[7] = static_cast<char>(S == heongpu::Scheme::CKKS
                                            ? heongpu::scheme_type::bfv
                                            : heongpu::scheme_type::ckks);
    expect_rejected(other_scheme);
}

TYPED_TEST(SerializationFormat, Corrupted_Context_Is_Rejected)
{
    constexpr auto S = TestFixture::S;
    std::string binary = save(*this->a.context);
    binary[8] ^= 1;
    auto context = heongpu::GenHEContext<S>();
    EXPECT_THROW(load(*context, binary), heongpu::SerializationError);
}

// A decrypted plaintext can be saved and loaded like an encoded one.
TYPED_TEST(SerializationFormat, Decrypted_Plaintext_Can_Be_Saved)
{
    constexpr auto S = TestFixture::S;
    auto& a = this->a;
    auto ciphertext = a.encrypt();
    heongpu::HEDecryptor<S> decryptor(a.context, a.secret_key);
    heongpu::Plaintext<S> decrypted(a.context);
    decryptor.decrypt(decrypted, ciphertext);
    const std::string binary = save(decrypted);
    heongpu::Plaintext<S> loaded;
    load(loaded, binary);
    EXPECT_EQ(save(loaded), binary);
}

// Contexts and keys store a key switching byte, 1 or 2 in every version; data
// with another value is rejected.
TYPED_TEST(SerializationFormat, Unknown_Key_Switching_Byte_Is_Rejected)
{
    constexpr auto S = TestFixture::S;
    auto& a = this->a;
    for (char method : {0, 3})
    {
        std::string context_binary = save(*a.context);
        context_binary[header_size + 2] = method;
        auto context = heongpu::GenHEContext<S>();
        EXPECT_THROW(load(*context, context_binary),
                     heongpu::SerializationError);

        std::string key_binary = save(a.relin_key);
        key_binary[header_size + 1] = method;
        heongpu::Relinkey<S> key;
        EXPECT_THROW(load(key, key_binary), heongpu::SerializationError);
    }
}

// 1 is the format v1, which HEonGPU 2.0 no longer writes.
TYPED_TEST(SerializationFormat, Unknown_Format_Is_Rejected)
{
    for (int format : {1, 3})
    {
        std::stringstream stream;
        EXPECT_THROW(
            this->a.encrypt().save(
                stream, static_cast<heongpu::serialization_format>(format)),
            heongpu::ParameterError);
        EXPECT_TRUE(stream.str().empty());
    }
}

TYPED_TEST(SerializationFormat, Loaded_Keys_Give_The_Same_Results)
{
    constexpr auto S = TestFixture::S;
    using Ciphertext = heongpu::Ciphertext<S>;
    auto& a = this->a;
    auto ciphertext = a.encrypt();

    auto data = [](Ciphertext& c)
    {
        std::vector<Data64> values;
        c.get_data(values);
        return values;
    };
    auto expect_same = [&](auto operation, auto& key)
    {
        std::decay_t<decltype(key)> loaded;
        load(loaded, save(key));
        Ciphertext expected(a.context), result(a.context);
        operation(key, expected);
        operation(loaded, result);
        EXPECT_EQ(data(result), data(expected));
    };

    expect_same(
        [&](heongpu::Relinkey<S>& key, Ciphertext& output)
        {
            a.operators.multiply(ciphertext, ciphertext, output);
            a.operators.relinearize_inplace(output, key);
        },
        a.relin_key);
    expect_same([&](heongpu::Galoiskey<S>& key, Ciphertext& output)
                { rotate(a.operators, ciphertext, output, key, 1); },
                a.galois_key);
    expect_same([&](heongpu::Switchkey<S>& key, Ciphertext& output)
                { a.operators.keyswitch(ciphertext, output, key); },
                a.switch_key);
}

// Earlier versions wrote KEYSWITCHING_METHOD_I for contexts with one P prime
// and for their keys; such data loads and gives the same results.
TYPED_TEST(SerializationFormat, Method_I_Data_Of_Earlier_Versions_Loads)
{
    constexpr auto S = TestFixture::S;
    using Ciphertext = heongpu::Ciphertext<S>;
    auto& a = this->a;
    auto ciphertext = a.encrypt();
    constexpr char method_I = 1, method_II = 2;

    std::string context_binary = save(*a.context);
    ASSERT_EQ(context_binary[header_size + 2], method_II);
    context_binary[header_size + 2] = method_I;
    auto context = heongpu::GenHEContext<S>();
    load(*context, context_binary);
    EXPECT_EQ(context->to_string(), a.context->to_string());

    auto data = [](Ciphertext& c)
    {
        std::vector<Data64> values;
        c.get_data(values);
        return values;
    };
    auto expect_same = [&](auto operation, auto& key)
    {
        std::string binary = save(key);
        ASSERT_EQ(binary[header_size + 1], method_II);
        binary[header_size + 1] = method_I;
        std::decay_t<decltype(key)> loaded;
        load(loaded, binary);
        Ciphertext expected(a.context), result(a.context);
        operation(key, expected);
        operation(loaded, result);
        EXPECT_EQ(data(result), data(expected));
    };

    expect_same(
        [&](heongpu::Relinkey<S>& key, Ciphertext& output)
        {
            a.operators.multiply(ciphertext, ciphertext, output);
            a.operators.relinearize_inplace(output, key);
        },
        a.relin_key);
    expect_same([&](heongpu::Galoiskey<S>& key, Ciphertext& output)
                { rotate(a.operators, ciphertext, output, key, 1); },
                a.galois_key);
    expect_same([&](heongpu::Switchkey<S>& key, Ciphertext& output)
                { a.operators.keyswitch(ciphertext, output, key); },
                a.switch_key);
}
