// Copyright 2024-2026 Alişah Özcan
// Copyright 2026 enCRYPTON-Labs
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#include <heongpu/heongpu.hpp>
#include <gtest/gtest.h>
#include <sstream>

template <typename T>
bool fix_point_equal(T input1, T input2, T epsilon = static_cast<T>(1e-4))
{
    return std::fabs(input1 - input2) < epsilon;
}

template <typename T>
bool fix_point_array_check(const std::vector<T>& array1,
                           const std::vector<T>& array2,
                           T epsilon = static_cast<T>(1e-4))
{
    if (array1.size() != array2.size())
    {
        return false;
    }

    for (size_t i = 0; i < array1.size(); ++i)
    {
        if (!fix_point_equal(array1[i], array2[i], epsilon))
        {
            return false;
        }
    }

    return true;
}

TEST(HEonGPU, CKKS_Relinearization_Keyswitching_Method_I)
{
    {
        size_t poly_modulus_degree = 4096;
        heongpu::HEContext<heongpu::Scheme::CKKS> context =
            heongpu::GenHEContext<heongpu::Scheme::CKKS>(
                heongpu::sec_level_type::none);
        context->set_poly_modulus_degree(poly_modulus_degree);
        context->set_coeff_modulus_bit_sizes({40, 30, 30}, {40});
        context->generate();

        heongpu::HEKeyGenerator<heongpu::Scheme::CKKS> keygen(context);
        heongpu::Secretkey<heongpu::Scheme::CKKS> secret_key(context);
        keygen.generate_secret_key(secret_key);

        heongpu::Publickey<heongpu::Scheme::CKKS> public_key(context);
        keygen.generate_public_key(public_key, secret_key);

        heongpu::Relinkey<heongpu::Scheme::CKKS> relin_key(context);
        keygen.generate_relin_key(relin_key, secret_key);

        heongpu::HEEncoder<heongpu::Scheme::CKKS> encoder(context);
        heongpu::HEEncryptor<heongpu::Scheme::CKKS> encryptor(context,
                                                              public_key);
        heongpu::HEDecryptor<heongpu::Scheme::CKKS> decryptor(context,
                                                              secret_key);
        heongpu::HEArithmeticOperator<heongpu::Scheme::CKKS> operators(context,
                                                                       encoder);

        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<> dis(0.0, 1.0);
        const int row_size = poly_modulus_degree / 2;
        std::vector<double> message1(row_size, 0);
        std::vector<double> message2(row_size, 0);
        for (int i = 0; i < row_size; i++)
        {
            message1[i] = dis(gen);
            message2[i] = dis(gen);
        }

        std::vector<double> message_multiplication_result(row_size, 0);
        for (int i = 0; i < row_size; i++)
        {
            message_multiplication_result[i] = message1[i] * message2[i];
        }

        double scale = pow(2.0, 30);
        heongpu::Plaintext<heongpu::Scheme::CKKS> P1(context);
        encoder.encode(P1, message1, scale);

        heongpu::Plaintext<heongpu::Scheme::CKKS> P2(context);
        encoder.encode(P2, message2, scale);

        heongpu::Ciphertext<heongpu::Scheme::CKKS> C1(context);
        encryptor.encrypt(C1, P1);

        heongpu::Ciphertext<heongpu::Scheme::CKKS> C2(context);
        encryptor.encrypt(C2, P2);

        operators.multiply_inplace(C1, C2);
        operators.relinearize_inplace(C1, relin_key);
        operators.rescale_inplace(C1);

        heongpu::Plaintext<heongpu::Scheme::CKKS> P3(context);
        decryptor.decrypt(P3, C1);

        std::vector<double> gpu_result;
        encoder.decode(gpu_result, P3);

        cudaDeviceSynchronize();

        EXPECT_EQ(
            fix_point_array_check(message_multiplication_result, gpu_result),
            true);
    }

    cudaDeviceSynchronize();

    {
        size_t poly_modulus_degree = 8192;
        heongpu::HEContext<heongpu::Scheme::CKKS> context =
            heongpu::GenHEContext<heongpu::Scheme::CKKS>(
                heongpu::sec_level_type::none);
        context->set_poly_modulus_degree(poly_modulus_degree);
        context->set_coeff_modulus_bit_sizes({40, 30, 30, 30, 30}, {40});
        context->generate();

        heongpu::HEKeyGenerator<heongpu::Scheme::CKKS> keygen(context);
        heongpu::Secretkey<heongpu::Scheme::CKKS> secret_key(context);
        keygen.generate_secret_key(secret_key);

        heongpu::Publickey<heongpu::Scheme::CKKS> public_key(context);
        keygen.generate_public_key(public_key, secret_key);

        heongpu::Relinkey<heongpu::Scheme::CKKS> relin_key(context);
        keygen.generate_relin_key(relin_key, secret_key);

        heongpu::HEEncoder<heongpu::Scheme::CKKS> encoder(context);
        heongpu::HEEncryptor<heongpu::Scheme::CKKS> encryptor(context,
                                                              public_key);
        heongpu::HEDecryptor<heongpu::Scheme::CKKS> decryptor(context,
                                                              secret_key);
        heongpu::HEArithmeticOperator<heongpu::Scheme::CKKS> operators(context,
                                                                       encoder);

        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<> dis(0.0, 1.0);
        const int row_size = poly_modulus_degree / 2;
        std::vector<double> message1(row_size, 0);
        std::vector<double> message2(row_size, 0);
        for (int i = 0; i < row_size; i++)
        {
            message1[i] = dis(gen);
            message2[i] = dis(gen);
        }

        std::vector<double> message_multiplication_result(row_size, 0);
        for (int i = 0; i < row_size; i++)
        {
            message_multiplication_result[i] = message1[i] * message2[i];
        }

        double scale = pow(2.0, 30);
        heongpu::Plaintext<heongpu::Scheme::CKKS> P1(context);
        encoder.encode(P1, message1, scale);

        heongpu::Plaintext<heongpu::Scheme::CKKS> P2(context);
        encoder.encode(P2, message2, scale);

        heongpu::Ciphertext<heongpu::Scheme::CKKS> C1(context);
        encryptor.encrypt(C1, P1);

        heongpu::Ciphertext<heongpu::Scheme::CKKS> C2(context);
        encryptor.encrypt(C2, P2);

        operators.multiply_inplace(C1, C2);
        operators.relinearize_inplace(C1, relin_key);
        operators.rescale_inplace(C1);

        heongpu::Plaintext<heongpu::Scheme::CKKS> P3(context);
        decryptor.decrypt(P3, C1);

        std::vector<double> gpu_result;
        encoder.decode(gpu_result, P3);

        cudaDeviceSynchronize();

        EXPECT_EQ(
            fix_point_array_check(message_multiplication_result, gpu_result),
            true);
    }

    cudaDeviceSynchronize();

    {
        size_t poly_modulus_degree = 16384;
        heongpu::HEContext<heongpu::Scheme::CKKS> context =
            heongpu::GenHEContext<heongpu::Scheme::CKKS>(
                heongpu::sec_level_type::none);
        context->set_poly_modulus_degree(poly_modulus_degree);
        context->set_coeff_modulus_bit_sizes(
            {45, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35}, {45});
        context->generate();

        heongpu::HEKeyGenerator<heongpu::Scheme::CKKS> keygen(context);
        heongpu::Secretkey<heongpu::Scheme::CKKS> secret_key(context);
        keygen.generate_secret_key(secret_key);

        heongpu::Publickey<heongpu::Scheme::CKKS> public_key(context);
        keygen.generate_public_key(public_key, secret_key);

        heongpu::Relinkey<heongpu::Scheme::CKKS> relin_key(context);
        keygen.generate_relin_key(relin_key, secret_key);

        heongpu::HEEncoder<heongpu::Scheme::CKKS> encoder(context);
        heongpu::HEEncryptor<heongpu::Scheme::CKKS> encryptor(context,
                                                              public_key);
        heongpu::HEDecryptor<heongpu::Scheme::CKKS> decryptor(context,
                                                              secret_key);
        heongpu::HEArithmeticOperator<heongpu::Scheme::CKKS> operators(context,
                                                                       encoder);

        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<> dis(0.0, 1.0);
        const int row_size = poly_modulus_degree / 2;
        std::vector<double> message1(row_size, 0);
        std::vector<double> message2(row_size, 0);
        for (int i = 0; i < row_size; i++)
        {
            message1[i] = dis(gen);
            message2[i] = dis(gen);
        }

        std::vector<double> message_multiplication_result(row_size, 0);
        for (int i = 0; i < row_size; i++)
        {
            message_multiplication_result[i] = message1[i] * message2[i];
        }

        double scale = pow(2.0, 35);
        heongpu::Plaintext<heongpu::Scheme::CKKS> P1(context);
        encoder.encode(P1, message1, scale);

        heongpu::Plaintext<heongpu::Scheme::CKKS> P2(context);
        encoder.encode(P2, message2, scale);

        heongpu::Ciphertext<heongpu::Scheme::CKKS> C1(context);
        encryptor.encrypt(C1, P1);

        heongpu::Ciphertext<heongpu::Scheme::CKKS> C2(context);
        encryptor.encrypt(C2, P2);

        operators.multiply_inplace(C1, C2);
        operators.relinearize_inplace(C1, relin_key);
        operators.rescale_inplace(C1);

        heongpu::Plaintext<heongpu::Scheme::CKKS> P3(context);
        decryptor.decrypt(P3, C1);

        std::vector<double> gpu_result;
        encoder.decode(gpu_result, P3);

        cudaDeviceSynchronize();

        EXPECT_EQ(
            fix_point_array_check(message_multiplication_result, gpu_result),
            true);
    }

    cudaDeviceSynchronize();

    {
        size_t poly_modulus_degree = 32768;
        heongpu::HEContext<heongpu::Scheme::CKKS> context =
            heongpu::GenHEContext<heongpu::Scheme::CKKS>(
                heongpu::sec_level_type::none);
        context->set_poly_modulus_degree(poly_modulus_degree);
        context->set_coeff_modulus_bit_sizes({59, 40, 40, 40, 40, 40, 40, 40,
                                              40, 40, 40, 40, 40, 40, 40, 40,
                                              40, 40, 40},
                                             {59});
        context->generate();

        heongpu::HEKeyGenerator<heongpu::Scheme::CKKS> keygen(context);
        heongpu::Secretkey<heongpu::Scheme::CKKS> secret_key(context);
        keygen.generate_secret_key(secret_key);

        heongpu::Relinkey<heongpu::Scheme::CKKS> relin_key(context);
        keygen.generate_relin_key(relin_key, secret_key);

        heongpu::Publickey<heongpu::Scheme::CKKS> public_key(context);
        keygen.generate_public_key(public_key, secret_key);

        heongpu::HEEncoder<heongpu::Scheme::CKKS> encoder(context);
        heongpu::HEEncryptor<heongpu::Scheme::CKKS> encryptor(context,
                                                              public_key);
        heongpu::HEDecryptor<heongpu::Scheme::CKKS> decryptor(context,
                                                              secret_key);
        heongpu::HEArithmeticOperator<heongpu::Scheme::CKKS> operators(context,
                                                                       encoder);

        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<> dis(0.0, 1.0);
        const int row_size = poly_modulus_degree / 2;
        std::vector<double> message1(row_size, 0);
        std::vector<double> message2(row_size, 0);
        for (int i = 0; i < row_size; i++)
        {
            message1[i] = dis(gen);
            message2[i] = dis(gen);
        }

        std::vector<double> message_multiplication_result(row_size, 0);
        for (int i = 0; i < row_size; i++)
        {
            message_multiplication_result[i] = message1[i] * message2[i];
        }

        double scale = pow(2.0, 40);
        heongpu::Plaintext<heongpu::Scheme::CKKS> P1(context);
        encoder.encode(P1, message1, scale);

        heongpu::Plaintext<heongpu::Scheme::CKKS> P2(context);
        encoder.encode(P2, message2, scale);

        heongpu::Ciphertext<heongpu::Scheme::CKKS> C1(context);
        encryptor.encrypt(C1, P1);

        heongpu::Ciphertext<heongpu::Scheme::CKKS> C2(context);
        encryptor.encrypt(C2, P2);

        operators.multiply_inplace(C1, C2);
        operators.relinearize_inplace(C1, relin_key);
        operators.rescale_inplace(C1);

        heongpu::Plaintext<heongpu::Scheme::CKKS> P3(context);
        decryptor.decrypt(P3, C1);

        std::vector<double> gpu_result;
        encoder.decode(gpu_result, P3);

        cudaDeviceSynchronize();

        EXPECT_EQ(
            fix_point_array_check(message_multiplication_result, gpu_result),
            true);
    }

    cudaDeviceSynchronize();

    {
        size_t poly_modulus_degree = 65536;
        heongpu::HEContext<heongpu::Scheme::CKKS> context =
            heongpu::GenHEContext<heongpu::Scheme::CKKS>(
                heongpu::sec_level_type::none);
        context->set_poly_modulus_degree(poly_modulus_degree);
        context->set_coeff_modulus_bit_sizes(
            {59, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45,
             45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45,
             45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45},
            {59});
        context->generate();

        heongpu::HEKeyGenerator<heongpu::Scheme::CKKS> keygen(context);
        heongpu::Secretkey<heongpu::Scheme::CKKS> secret_key(context);
        keygen.generate_secret_key(secret_key);

        heongpu::Relinkey<heongpu::Scheme::CKKS> relin_key(context);
        keygen.generate_relin_key(relin_key, secret_key);

        heongpu::Publickey<heongpu::Scheme::CKKS> public_key(context);
        keygen.generate_public_key(public_key, secret_key);

        heongpu::HEEncoder<heongpu::Scheme::CKKS> encoder(context);
        heongpu::HEEncryptor<heongpu::Scheme::CKKS> encryptor(context,
                                                              public_key);
        heongpu::HEDecryptor<heongpu::Scheme::CKKS> decryptor(context,
                                                              secret_key);
        heongpu::HEArithmeticOperator<heongpu::Scheme::CKKS> operators(context,
                                                                       encoder);

        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<> dis(0.0, 1.0);
        const int row_size = poly_modulus_degree / 2;
        std::vector<double> message1(row_size, 0);
        std::vector<double> message2(row_size, 0);
        for (int i = 0; i < row_size; i++)
        {
            message1[i] = dis(gen);
            message2[i] = dis(gen);
        }

        std::vector<double> message_multiplication_result(row_size, 0);
        for (int i = 0; i < row_size; i++)
        {
            message_multiplication_result[i] = message1[i] * message2[i];
        }

        double scale = pow(2.0, 45);
        heongpu::Plaintext<heongpu::Scheme::CKKS> P1(context);
        encoder.encode(P1, message1, scale);

        heongpu::Plaintext<heongpu::Scheme::CKKS> P2(context);
        encoder.encode(P2, message2, scale);

        heongpu::Ciphertext<heongpu::Scheme::CKKS> C1(context);
        encryptor.encrypt(C1, P1);

        heongpu::Ciphertext<heongpu::Scheme::CKKS> C2(context);
        encryptor.encrypt(C2, P2);

        operators.multiply_inplace(C1, C2);
        operators.relinearize_inplace(C1, relin_key);
        operators.rescale_inplace(C1);

        heongpu::Plaintext<heongpu::Scheme::CKKS> P3(context);
        decryptor.decrypt(P3, C1);

        std::vector<double> gpu_result;
        encoder.decode(gpu_result, P3);

        cudaDeviceSynchronize();

        EXPECT_EQ(
            fix_point_array_check(message_multiplication_result, gpu_result),
            true);
    }
}

TEST(HEonGPU, CKKS_Relinearization_Keyswitching_Method_II)
{
    {
        size_t poly_modulus_degree = 4096;
        heongpu::HEContext<heongpu::Scheme::CKKS> context =
            heongpu::GenHEContext<heongpu::Scheme::CKKS>(
                heongpu::sec_level_type::none);
        context->set_poly_modulus_degree(poly_modulus_degree);
        context->set_coeff_modulus_bit_sizes({40, 30, 30}, {40, 40});
        context->generate();

        heongpu::HEKeyGenerator<heongpu::Scheme::CKKS> keygen(context);
        heongpu::Secretkey<heongpu::Scheme::CKKS> secret_key(context);
        keygen.generate_secret_key(secret_key);

        heongpu::Publickey<heongpu::Scheme::CKKS> public_key(context);
        keygen.generate_public_key(public_key, secret_key);

        heongpu::Relinkey<heongpu::Scheme::CKKS> relin_key(context);
        keygen.generate_relin_key(relin_key, secret_key);

        heongpu::HEEncoder<heongpu::Scheme::CKKS> encoder(context);
        heongpu::HEEncryptor<heongpu::Scheme::CKKS> encryptor(context,
                                                              public_key);
        heongpu::HEDecryptor<heongpu::Scheme::CKKS> decryptor(context,
                                                              secret_key);
        heongpu::HEArithmeticOperator<heongpu::Scheme::CKKS> operators(context,
                                                                       encoder);

        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<> dis(0.0, 1.0);
        const int row_size = poly_modulus_degree / 2;
        std::vector<double> message1(row_size, 0);
        std::vector<double> message2(row_size, 0);
        for (int i = 0; i < row_size; i++)
        {
            message1[i] = dis(gen);
            message2[i] = dis(gen);
        }

        std::vector<double> message_multiplication_result(row_size, 0);
        for (int i = 0; i < row_size; i++)
        {
            message_multiplication_result[i] = message1[i] * message2[i];
        }

        double scale = pow(2.0, 30);
        heongpu::Plaintext<heongpu::Scheme::CKKS> P1(context);
        encoder.encode(P1, message1, scale);

        heongpu::Plaintext<heongpu::Scheme::CKKS> P2(context);
        encoder.encode(P2, message2, scale);

        heongpu::Ciphertext<heongpu::Scheme::CKKS> C1(context);
        encryptor.encrypt(C1, P1);

        heongpu::Ciphertext<heongpu::Scheme::CKKS> C2(context);
        encryptor.encrypt(C2, P2);

        operators.multiply_inplace(C1, C2);
        operators.relinearize_inplace(C1, relin_key);
        operators.rescale_inplace(C1);

        heongpu::Plaintext<heongpu::Scheme::CKKS> P3(context);
        decryptor.decrypt(P3, C1);

        std::vector<double> gpu_result;
        encoder.decode(gpu_result, P3);

        cudaDeviceSynchronize();

        EXPECT_EQ(
            fix_point_array_check(message_multiplication_result, gpu_result),
            true);
    }

    cudaDeviceSynchronize();

    {
        size_t poly_modulus_degree = 8192;
        heongpu::HEContext<heongpu::Scheme::CKKS> context =
            heongpu::GenHEContext<heongpu::Scheme::CKKS>(
                heongpu::sec_level_type::none);
        context->set_poly_modulus_degree(poly_modulus_degree);
        context->set_coeff_modulus_bit_sizes({40, 30, 30, 30, 30}, {40, 40});
        context->generate();

        heongpu::HEKeyGenerator<heongpu::Scheme::CKKS> keygen(context);
        heongpu::Secretkey<heongpu::Scheme::CKKS> secret_key(context);
        keygen.generate_secret_key(secret_key);

        heongpu::Publickey<heongpu::Scheme::CKKS> public_key(context);
        keygen.generate_public_key(public_key, secret_key);

        heongpu::Relinkey<heongpu::Scheme::CKKS> relin_key(context);
        keygen.generate_relin_key(relin_key, secret_key);

        heongpu::HEEncoder<heongpu::Scheme::CKKS> encoder(context);
        heongpu::HEEncryptor<heongpu::Scheme::CKKS> encryptor(context,
                                                              public_key);
        heongpu::HEDecryptor<heongpu::Scheme::CKKS> decryptor(context,
                                                              secret_key);
        heongpu::HEArithmeticOperator<heongpu::Scheme::CKKS> operators(context,
                                                                       encoder);

        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<> dis(0.0, 1.0);
        const int row_size = poly_modulus_degree / 2;
        std::vector<double> message1(row_size, 0);
        std::vector<double> message2(row_size, 0);
        for (int i = 0; i < row_size; i++)
        {
            message1[i] = dis(gen);
            message2[i] = dis(gen);
        }

        std::vector<double> message_multiplication_result(row_size, 0);
        for (int i = 0; i < row_size; i++)
        {
            message_multiplication_result[i] = message1[i] * message2[i];
        }

        double scale = pow(2.0, 30);
        heongpu::Plaintext<heongpu::Scheme::CKKS> P1(context);
        encoder.encode(P1, message1, scale);

        heongpu::Plaintext<heongpu::Scheme::CKKS> P2(context);
        encoder.encode(P2, message2, scale);

        heongpu::Ciphertext<heongpu::Scheme::CKKS> C1(context);
        encryptor.encrypt(C1, P1);

        heongpu::Ciphertext<heongpu::Scheme::CKKS> C2(context);
        encryptor.encrypt(C2, P2);

        operators.multiply_inplace(C1, C2);
        operators.relinearize_inplace(C1, relin_key);
        operators.rescale_inplace(C1);

        heongpu::Plaintext<heongpu::Scheme::CKKS> P3(context);
        decryptor.decrypt(P3, C1);

        std::vector<double> gpu_result;
        encoder.decode(gpu_result, P3);

        cudaDeviceSynchronize();

        EXPECT_EQ(
            fix_point_array_check(message_multiplication_result, gpu_result),
            true);
    }

    cudaDeviceSynchronize();

    {
        size_t poly_modulus_degree = 16384;
        heongpu::HEContext<heongpu::Scheme::CKKS> context =
            heongpu::GenHEContext<heongpu::Scheme::CKKS>(
                heongpu::sec_level_type::none);
        context->set_poly_modulus_degree(poly_modulus_degree);
        context->set_coeff_modulus_bit_sizes(
            {45, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35, 35}, {45, 45});
        context->generate();

        heongpu::HEKeyGenerator<heongpu::Scheme::CKKS> keygen(context);
        heongpu::Secretkey<heongpu::Scheme::CKKS> secret_key(context);
        keygen.generate_secret_key(secret_key);

        heongpu::Publickey<heongpu::Scheme::CKKS> public_key(context);
        keygen.generate_public_key(public_key, secret_key);

        heongpu::Relinkey<heongpu::Scheme::CKKS> relin_key(context);
        keygen.generate_relin_key(relin_key, secret_key);

        heongpu::HEEncoder<heongpu::Scheme::CKKS> encoder(context);
        heongpu::HEEncryptor<heongpu::Scheme::CKKS> encryptor(context,
                                                              public_key);
        heongpu::HEDecryptor<heongpu::Scheme::CKKS> decryptor(context,
                                                              secret_key);
        heongpu::HEArithmeticOperator<heongpu::Scheme::CKKS> operators(context,
                                                                       encoder);

        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<> dis(0.0, 1.0);
        const int row_size = poly_modulus_degree / 2;
        std::vector<double> message1(row_size, 0);
        std::vector<double> message2(row_size, 0);
        for (int i = 0; i < row_size; i++)
        {
            message1[i] = dis(gen);
            message2[i] = dis(gen);
        }

        std::vector<double> message_multiplication_result(row_size, 0);
        for (int i = 0; i < row_size; i++)
        {
            message_multiplication_result[i] = message1[i] * message2[i];
        }

        double scale = pow(2.0, 35);
        heongpu::Plaintext<heongpu::Scheme::CKKS> P1(context);
        encoder.encode(P1, message1, scale);

        heongpu::Plaintext<heongpu::Scheme::CKKS> P2(context);
        encoder.encode(P2, message2, scale);

        heongpu::Ciphertext<heongpu::Scheme::CKKS> C1(context);
        encryptor.encrypt(C1, P1);

        heongpu::Ciphertext<heongpu::Scheme::CKKS> C2(context);
        encryptor.encrypt(C2, P2);

        operators.multiply_inplace(C1, C2);
        operators.relinearize_inplace(C1, relin_key);
        operators.rescale_inplace(C1);

        heongpu::Plaintext<heongpu::Scheme::CKKS> P3(context);
        decryptor.decrypt(P3, C1);

        std::vector<double> gpu_result;
        encoder.decode(gpu_result, P3);

        cudaDeviceSynchronize();

        EXPECT_EQ(
            fix_point_array_check(message_multiplication_result, gpu_result),
            true);
    }

    cudaDeviceSynchronize();

    {
        size_t poly_modulus_degree = 32768;
        heongpu::HEContext<heongpu::Scheme::CKKS> context =
            heongpu::GenHEContext<heongpu::Scheme::CKKS>(
                heongpu::sec_level_type::none);
        context->set_poly_modulus_degree(poly_modulus_degree);
        context->set_coeff_modulus_bit_sizes({59, 40, 40, 40, 40, 40, 40, 40,
                                              40, 40, 40, 40, 40, 40, 40, 40,
                                              40, 40, 40},
                                             {59, 59});
        context->generate();

        heongpu::HEKeyGenerator<heongpu::Scheme::CKKS> keygen(context);
        heongpu::Secretkey<heongpu::Scheme::CKKS> secret_key(context);
        keygen.generate_secret_key(secret_key);

        heongpu::Publickey<heongpu::Scheme::CKKS> public_key(context);
        keygen.generate_public_key(public_key, secret_key);

        heongpu::Relinkey<heongpu::Scheme::CKKS> relin_key(context);
        keygen.generate_relin_key(relin_key, secret_key);

        heongpu::HEEncoder<heongpu::Scheme::CKKS> encoder(context);
        heongpu::HEEncryptor<heongpu::Scheme::CKKS> encryptor(context,
                                                              public_key);
        heongpu::HEDecryptor<heongpu::Scheme::CKKS> decryptor(context,
                                                              secret_key);
        heongpu::HEArithmeticOperator<heongpu::Scheme::CKKS> operators(context,
                                                                       encoder);

        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<> dis(0.0, 1.0);
        const int row_size = poly_modulus_degree / 2;
        std::vector<double> message1(row_size, 0);
        std::vector<double> message2(row_size, 0);
        for (int i = 0; i < row_size; i++)
        {
            message1[i] = dis(gen);
            message2[i] = dis(gen);
        }

        std::vector<double> message_multiplication_result(row_size, 0);
        for (int i = 0; i < row_size; i++)
        {
            message_multiplication_result[i] = message1[i] * message2[i];
        }

        double scale = pow(2.0, 40);
        heongpu::Plaintext<heongpu::Scheme::CKKS> P1(context);
        encoder.encode(P1, message1, scale);

        heongpu::Plaintext<heongpu::Scheme::CKKS> P2(context);
        encoder.encode(P2, message2, scale);

        heongpu::Ciphertext<heongpu::Scheme::CKKS> C1(context);
        encryptor.encrypt(C1, P1);

        heongpu::Ciphertext<heongpu::Scheme::CKKS> C2(context);
        encryptor.encrypt(C2, P2);

        operators.multiply_inplace(C1, C2);
        operators.relinearize_inplace(C1, relin_key);
        operators.rescale_inplace(C1);

        heongpu::Plaintext<heongpu::Scheme::CKKS> P3(context);
        decryptor.decrypt(P3, C1);

        std::vector<double> gpu_result;
        encoder.decode(gpu_result, P3);

        cudaDeviceSynchronize();

        EXPECT_EQ(
            fix_point_array_check(message_multiplication_result, gpu_result),
            true);
    }

    cudaDeviceSynchronize();

    {
        size_t poly_modulus_degree = 65536;
        heongpu::HEContext<heongpu::Scheme::CKKS> context =
            heongpu::GenHEContext<heongpu::Scheme::CKKS>(
                heongpu::sec_level_type::none);
        context->set_poly_modulus_degree(poly_modulus_degree);
        context->set_coeff_modulus_bit_sizes(
            {59, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45,
             45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45,
             45, 45, 45, 45, 45, 45, 45, 45, 45, 45, 45},
            {59, 59});
        context->generate();

        heongpu::HEKeyGenerator<heongpu::Scheme::CKKS> keygen(context);
        heongpu::Secretkey<heongpu::Scheme::CKKS> secret_key(context);
        keygen.generate_secret_key(secret_key);

        heongpu::Publickey<heongpu::Scheme::CKKS> public_key(context);
        keygen.generate_public_key(public_key, secret_key);

        heongpu::Relinkey<heongpu::Scheme::CKKS> relin_key(context);
        keygen.generate_relin_key(relin_key, secret_key);

        heongpu::HEEncoder<heongpu::Scheme::CKKS> encoder(context);
        heongpu::HEEncryptor<heongpu::Scheme::CKKS> encryptor(context,
                                                              public_key);
        heongpu::HEDecryptor<heongpu::Scheme::CKKS> decryptor(context,
                                                              secret_key);
        heongpu::HEArithmeticOperator<heongpu::Scheme::CKKS> operators(context,
                                                                       encoder);

        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<> dis(0.0, 1.0);
        const int row_size = poly_modulus_degree / 2;
        std::vector<double> message1(row_size, 0);
        std::vector<double> message2(row_size, 0);
        for (int i = 0; i < row_size; i++)
        {
            message1[i] = dis(gen);
            message2[i] = dis(gen);
        }

        std::vector<double> message_multiplication_result(row_size, 0);
        for (int i = 0; i < row_size; i++)
        {
            message_multiplication_result[i] = message1[i] * message2[i];
        }

        double scale = pow(2.0, 45);
        heongpu::Plaintext<heongpu::Scheme::CKKS> P1(context);
        encoder.encode(P1, message1, scale);

        heongpu::Plaintext<heongpu::Scheme::CKKS> P2(context);
        encoder.encode(P2, message2, scale);

        heongpu::Ciphertext<heongpu::Scheme::CKKS> C1(context);
        encryptor.encrypt(C1, P1);

        heongpu::Ciphertext<heongpu::Scheme::CKKS> C2(context);
        encryptor.encrypt(C2, P2);

        operators.multiply_inplace(C1, C2);
        operators.relinearize_inplace(C1, relin_key);
        operators.rescale_inplace(C1);

        heongpu::Plaintext<heongpu::Scheme::CKKS> P3(context);
        decryptor.decrypt(P3, C1);

        std::vector<double> gpu_result;
        encoder.decode(gpu_result, P3);

        cudaDeviceSynchronize();

        EXPECT_EQ(
            fix_point_array_check(message_multiplication_result, gpu_result),
            true);
    }

    cudaDeviceSynchronize();
}

// multiply_relinearize and multiply_relinearize_rescale give the ciphertexts
// of multiply, relinearize_inplace and rescale_inplace.
TEST(HEonGPU, CKKS_Multiply_Relinearize_Fused)
{
    struct Case
    {
        size_t poly_modulus_degree;
        std::vector<int> q_bits;
        std::vector<int> p_bits;
        double scale;
    };
    const std::vector<Case> cases = {
        {4096, {40, 30, 30}, {40}, std::pow(2.0, 30)},
        {8192, {40, 30, 30, 30, 30}, {40, 40}, std::pow(2.0, 30)},
        {16384, {50, 40, 40, 40, 40, 40}, {50, 50, 50}, std::pow(2.0, 40)}};

    auto bytes = [](const heongpu::Ciphertext<heongpu::Scheme::CKKS>& ct)
    {
        std::stringstream stream;
        ct.save(stream);
        return stream.str();
    };

    for (const Case& c : cases)
    {
        heongpu::HEContext<heongpu::Scheme::CKKS> context =
            heongpu::GenHEContext<heongpu::Scheme::CKKS>(
                heongpu::sec_level_type::none);
        context->set_poly_modulus_degree(c.poly_modulus_degree);
        context->set_coeff_modulus_bit_sizes(c.q_bits, c.p_bits);
        context->generate();

        heongpu::HEKeyGenerator<heongpu::Scheme::CKKS> keygen(context);
        heongpu::Secretkey<heongpu::Scheme::CKKS> secret_key(context);
        keygen.generate_secret_key(secret_key);

        heongpu::Publickey<heongpu::Scheme::CKKS> public_key(context);
        keygen.generate_public_key(public_key, secret_key);

        heongpu::Relinkey<heongpu::Scheme::CKKS> relin_key(context);
        keygen.generate_relin_key(relin_key, secret_key);

        heongpu::HEEncoder<heongpu::Scheme::CKKS> encoder(context);
        heongpu::HEEncryptor<heongpu::Scheme::CKKS> encryptor(context,
                                                              public_key);
        heongpu::HEDecryptor<heongpu::Scheme::CKKS> decryptor(context,
                                                              secret_key);
        heongpu::HEArithmeticOperator<heongpu::Scheme::CKKS> operators(context,
                                                                       encoder);

        std::mt19937 gen(5);
        std::uniform_real_distribution<> dis(0.0, 1.0);
        const int row_size = c.poly_modulus_degree / 2;
        std::vector<double> message1(row_size), message2(row_size);
        std::vector<double> expected_values(row_size);
        for (int i = 0; i < row_size; i++)
        {
            message1[i] = dis(gen);
            message2[i] = dis(gen);
            const double product = message1[i] * message2[i];
            expected_values[i] = product * product;
        }

        heongpu::Plaintext<heongpu::Scheme::CKKS> P1(context), P2(context);
        encoder.encode(P1, message1, c.scale);
        encoder.encode(P2, message2, c.scale);
        heongpu::Ciphertext<heongpu::Scheme::CKKS> C1(context), C2(context);
        encryptor.encrypt(C1, P1);
        encryptor.encrypt(C2, P2);

        heongpu::Ciphertext<heongpu::Scheme::CKKS> expected(context);
        operators.multiply(C1, C2, expected);
        operators.relinearize_inplace(expected, relin_key);
        heongpu::Ciphertext<heongpu::Scheme::CKKS> fused(context);
        operators.multiply_relinearize(C1, C2, fused, relin_key);
        EXPECT_EQ(bytes(fused), bytes(expected));

        operators.rescale_inplace(expected);
        operators.multiply_relinearize_rescale(C1, C2, fused, relin_key);
        EXPECT_EQ(bytes(fused), bytes(expected));

        // One level lower, with the output in place of both inputs.
        heongpu::Ciphertext<heongpu::Scheme::CKKS> square(context);
        operators.multiply(expected, expected, square);
        operators.relinearize_inplace(square, relin_key);
        operators.rescale_inplace(square);
        operators.multiply_relinearize_rescale(fused, fused, fused, relin_key);
        EXPECT_EQ(bytes(fused), bytes(square));

        heongpu::Plaintext<heongpu::Scheme::CKKS> P3(context);
        decryptor.decrypt(P3, fused);
        std::vector<double> result;
        encoder.decode(result, P3);
        EXPECT_TRUE(fix_point_array_check(expected_values, result, 1e-3));
    }
}

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
