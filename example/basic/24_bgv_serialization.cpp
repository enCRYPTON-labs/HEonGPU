// Copyright 2024-2026 Alişah Özcan
// Copyright 2026 enCRYPTON-Labs
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#include <heongpu/heongpu.hpp>
#include "../example_util.h"
#include <filesystem>

// Serialization of the BGV objects: the context, the keys, plaintexts and
// ciphertexts, which keep their level and correction factor. Every object
// has save(std::ostream&) and load(std::istream&); heongpu::serializer
// compresses the data and writes it to a file. See 13_bfv_serialization for
// more about serialization.

// Set up HE Scheme
constexpr auto Scheme = heongpu::Scheme::BGV;

int main(int argc, char* argv[])
{
    // 1. Context: the parameters, saved before generate().
    heongpu::HEParams<Scheme> params;
    params.multiplicative_depth = 2;
    params.plain_modulus_bit_size = 20;
    heongpu::HEContext<Scheme> context = params.make_context();

    std::stringstream ctx_stream;
    context->save(ctx_stream);
    heongpu::HEContext<Scheme> loaded_context = heongpu::GenHEContext<Scheme>();
    loaded_context->load(ctx_stream);
    loaded_context->print_parameters();
    const int poly_modulus_degree = loaded_context->get_poly_modulus_degree();

    // 2. Keys, through the serializer and through streams.
    heongpu::HEKeyGenerator<Scheme> keygen(loaded_context);
    heongpu::Secretkey<Scheme> secret_key(loaded_context);
    keygen.generate_secret_key(secret_key);
    auto sk_buffer = heongpu::serializer::serialize(secret_key);
    auto secret_key2 =
        heongpu::serializer::deserialize<heongpu::Secretkey<Scheme>>(sk_buffer);

    heongpu::Publickey<Scheme> public_key(loaded_context);
    keygen.generate_public_key(public_key, secret_key2);
    heongpu::serializer::save_to_file(public_key, "bgv_public_key.bin");
    auto public_key2 =
        heongpu::serializer::load_from_file<heongpu::Publickey<Scheme>>(
            "bgv_public_key.bin");
    std::filesystem::remove("bgv_public_key.bin");

    heongpu::Relinkey<Scheme> relin_key(loaded_context);
    keygen.generate_relin_key(relin_key, secret_key2);
    std::stringstream rk_stream;
    relin_key.save(rk_stream);
    heongpu::Relinkey<Scheme> relin_key2;
    relin_key2.load(rk_stream);

    std::vector<int> galois_shifts = {1, 3};
    heongpu::Galoiskey<Scheme> galois_key(loaded_context, galois_shifts);
    keygen.generate_galois_key(galois_key, secret_key2);
    std::stringstream gk_stream;
    galois_key.save(gk_stream);
    heongpu::Galoiskey<Scheme> galois_key2;
    galois_key2.load(gk_stream);

    heongpu::HEEncoder<Scheme> encoder(loaded_context);
    heongpu::HEEncryptor<Scheme> encryptor(loaded_context, public_key2);
    heongpu::HEDecryptor<Scheme> decryptor(loaded_context, secret_key2);
    heongpu::HEArithmeticOperator<Scheme> operators(loaded_context, encoder);

    // 3. Plaintext.
    std::vector<uint64_t> message(poly_modulus_degree, 8ULL);
    message[0] = 1ULL;
    message[1] = 12ULL;
    message[2] = 23ULL;
    heongpu::Plaintext<Scheme> plain1(loaded_context);
    encoder.encode(plain1, message);
    std::stringstream pt_stream;
    plain1.save(pt_stream);
    heongpu::Plaintext<Scheme> plain2;
    plain2.load(pt_stream);

    // 4. A ciphertext of a lower level, with its correction factor.
    heongpu::Ciphertext<Scheme> cipher1(loaded_context);
    encryptor.encrypt(cipher1, plain2);
    operators.multiply_relinearize_mod_switch(cipher1, cipher1, cipher1,
                                              relin_key2);
    std::cout << "Saved: " << cipher1 << std::endl;
    std::stringstream ct_stream;
    cipher1.save(ct_stream);
    heongpu::Ciphertext<Scheme> cipher2;
    cipher2.load(ct_stream);
    std::cout << "Loaded: " << cipher2 << std::endl;

    // 5. Continue with the loaded objects.
    operators.rotate_rows_inplace(cipher2, galois_key2, 1);
    heongpu::Plaintext<Scheme> result_plain(loaded_context);
    decryptor.decrypt(result_plain, cipher2);
    std::vector<uint64_t> result;
    encoder.decode(result, result_plain);

    //  [144, 529, 64, 64, ..., 64, 1]
    std::cout << "Squared and rotated by 1:" << std::endl;
    display_vector(result);

    return EXIT_SUCCESS;
}
