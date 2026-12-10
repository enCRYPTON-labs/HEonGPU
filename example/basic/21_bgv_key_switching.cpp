// Copyright 2024-2026 Alişah Özcan
// Copyright 2026 enCRYPTON-Labs
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#include <heongpu/heongpu.hpp>
#include "../example_util.h"

// Set up HE Scheme
constexpr auto Scheme = heongpu::Scheme::BGV;

int main(int argc, char* argv[])
{
    heongpu::HEParams<Scheme> params;
    params.poly_modulus_degree = 16384;
    params.multiplicative_depth = 2;
    params.plain_modulus = 786433;

    heongpu::HEContext<Scheme> context = params.make_context();
    context->generate();
    context->print_parameters();
    const int poly_modulus_degree = context->get_poly_modulus_degree();

    // Generate keys: the public key for encryption, the secret key for
    // decryption, and the evaluation keys (relinearization, Galois and
    // switch keys). As for all BGV keys, their errors are multiples of t.
    heongpu::HEKeyGenerator<Scheme> keygen(context);
    heongpu::Secretkey<Scheme> secret_key(context);
    keygen.generate_secret_key(secret_key);

    heongpu::Publickey<Scheme> public_key(context);
    keygen.generate_public_key(public_key, secret_key);

    heongpu::Relinkey<Scheme> relin_key(context);
    keygen.generate_relin_key(relin_key, secret_key);

    // The keys of the power of two shifts, and of the column rotation.
    // Alternatively, the keys of given shifts:
    // std::vector<int> shifts = {3, -1};
    // heongpu::Galoiskey<Scheme> galois_key(context, shifts);
    heongpu::Galoiskey<Scheme> galois_key(context);
    keygen.generate_galois_key(galois_key, secret_key);

    // A switch key from secret_key to secret_key2, stored in host memory.
    heongpu::Secretkey<Scheme> secret_key2(context);
    keygen.generate_secret_key(secret_key2);
    heongpu::Switchkey<Scheme> switch_key1_to_key2(context);
    keygen.generate_switch_key(switch_key1_to_key2, secret_key2, secret_key,
                               heongpu::ExecutionOptions().set_storage_type(
                                   heongpu::storage_type::host));

    heongpu::HEEncoder<Scheme> encoder(context);
    heongpu::HEEncryptor<Scheme> encryptor(context, public_key);
    heongpu::HEDecryptor<Scheme> decryptor_key1(context, secret_key);
    heongpu::HEDecryptor<Scheme> decryptor_key2(context, secret_key2);
    heongpu::HEArithmeticOperator<Scheme> operators(context, encoder);

    const int row_size = poly_modulus_degree / 2;
    std::vector<uint64_t> message(poly_modulus_degree, 8ULL);
    message[0] = 1ULL;
    message[1] = 12ULL;
    message[2] = 23ULL;
    message[3] = 31ULL;
    message[row_size] = 7ULL;
    message[row_size + 1] = 54ULL;
    message[row_size + 2] = 6ULL;
    message[row_size + 3] = 100ULL;

    //  [1,  12,  23,  31,  8,  8, ...,  8]
    //  [7,  54,  6,  100,  8,  8, ...,  8]
    std::cout << "Message plaintext matrix:" << std::endl;
    display_matrix(message, row_size);

    heongpu::Plaintext<Scheme> P1(context);
    encoder.encode(P1, message);
    heongpu::Ciphertext<Scheme> C1(context);
    encryptor.encrypt(C1, P1);

    std::cout << "Square message and switch to the next level." << std::endl;
    operators.multiply_relinearize_mod_switch(C1, C1, C1, relin_key);

    auto decrypt = [&](heongpu::HEDecryptor<Scheme>& decryptor,
                       const heongpu::Ciphertext<Scheme>& ciphertext)
    {
        std::cout << "Noise budget: "
                  << decryptor.remainder_noise_budget(ciphertext) << " bits"
                  << std::endl;
        heongpu::Plaintext<Scheme> plain(context);
        decryptor.decrypt(plain, ciphertext);
        std::vector<uint64_t> result;
        encoder.decode(result, plain);
        display_matrix(result, row_size);
    };

    //  [1,  144,   529, 961,   64, 64, ...,  64]
    //  [49, 2916, 36,  10000, 64, 64, ...,  64]
    decrypt(decryptor_key1, C1);

    // Rotations work at any level and keep the correction factor.
    std::cout << "Shift rows by +3:" << std::endl;
    operators.rotate_rows_inplace(C1, galois_key, 3);

    //  [961, 64, 64, 64, 64, ..., 64, 64,  1,144,529 ]
    //  [10000, 64, 64, 64, 64, ..., 64, 64, 49,2916, 36 ]
    decrypt(decryptor_key1, C1);

    std::cout << "Switch columns:" << std::endl;
    operators.rotate_columns(C1, C1, galois_key);

    //  [10000, 64, 64, 64, 64, ..., 64, 64, 49,2916, 36 ]
    //  [961, 64, 64, 64, 64, ..., 64, 64,  1,144,529 ]
    decrypt(decryptor_key1, C1);

    // Several rotations of one ciphertext share the first part of key
    // switching.
    std::cout << "Hoisted rotations by 1, 2 and -1:" << std::endl;
    std::vector<heongpu::Ciphertext<Scheme>> rotated =
        operators.rotate_rows_hoisted(C1, galois_key, {1, 2, -1});
    decrypt(decryptor_key1, rotated[1]);

    std::cout << "Change ciphertext secret key from secret_key to "
                 "secret_key2:"
              << std::endl;
    operators.keyswitch(C1, C1, switch_key1_to_key2);
    decrypt(decryptor_key2, C1);

    return EXIT_SUCCESS;
}
