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
    // BGV computes on integers modulo the plaintext modulus t, as BFV does,
    // but its ciphertexts have levels: the coefficient modulus Q is a chain
    // of primes, and mod_switch drops the last prime after a multiplication,
    // which brings the noise back down. HEParams gives Q one prime per
    // multiplication and one prime for the lowest level.
    heongpu::HEParams<Scheme> params;
    params.multiplicative_depth = 2;

    // The plaintext modulus: the largest prime of 20 bits that is 1 mod 2N,
    // which batching needs. Alternatively, set params.plain_modulus.
    params.plain_modulus_bit_size = 20;

    heongpu::HEParameterSet<Scheme> parameters = params.generate();
    std::cout << parameters << std::endl;

    // The parameters can also be set by hand; the first prime of Q is the
    // prime of the lowest level:
    // heongpu::HEContext<Scheme> context = heongpu::GenHEContext<Scheme>(
    //     heongpu::sec_level_type::sec128);
    // context->set_poly_modulus_degree(8192);
    // context->set_coeff_modulus_bit_sizes({38, 36, 36}, {39, 39});
    // context->set_plain_modulus(1032193);
    heongpu::HEContext<Scheme> context = parameters.make_context();
    const size_t poly_modulus_degree = parameters.poly_modulus_degree;
    context->generate();
    context->print_parameters();

    // Generate keys: the public key for encryption, the secret key for
    // decryption and the relinearization key for multiplications.
    heongpu::HEKeyGenerator<Scheme> keygen(context);
    heongpu::Secretkey<Scheme> secret_key(context);
    keygen.generate_secret_key(secret_key);

    heongpu::Publickey<Scheme> public_key(context);
    keygen.generate_public_key(public_key, secret_key);

    heongpu::Relinkey<Scheme> relin_key(context);
    keygen.generate_relin_key(relin_key, secret_key);

    heongpu::HEEncoder<Scheme> encoder(context);
    heongpu::HEEncryptor<Scheme> encryptor(context, public_key);
    heongpu::HEDecryptor<Scheme> decryptor(context, secret_key);
    heongpu::HEArithmeticOperator<Scheme> operators(context, encoder);

    // The slots form a matrix of two rows.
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
    std::cout << "Fresh ciphertext: " << C1 << std::endl;
    std::cout << "Noise budget: " << decryptor.remainder_noise_budget(C1)
              << " bits" << std::endl;

    // A multiplication with relinearization and mod_switch. The ciphertext
    // moves to the next level and keeps about the noise of a fresh one;
    // multiply_relinearize_mod_switch does the same in one call.
    std::cout << "Square message homomorphically." << std::endl;
    operators.multiply_inplace(C1, C1);
    operators.relinearize_inplace(C1, relin_key);
    std::cout << "Noise budget after the multiplication: "
              << decryptor.remainder_noise_budget(C1) << " bits" << std::endl;
    operators.mod_switch_inplace(C1);
    std::cout << "After mod_switch: " << C1 << std::endl;
    std::cout << "Noise budget: " << decryptor.remainder_noise_budget(C1)
              << " bits" << std::endl;

    // mod_switch multiplies the message by the inverse of the dropped prime
    // modulo t, which the ciphertext records as its correction factor; the
    // decryptor removes it.
    heongpu::Plaintext<Scheme> P2(context);
    decryptor.decrypt(P2, C1);
    std::vector<uint64_t> check1;
    encoder.decode(check1, P2);

    //  [1,  144,   529, 961,   64, 64, ...,  64]
    //  [49, 2916, 36,  10000, 64, 64, ...,  64]
    std::cout << "Check result:" << std::endl;
    display_matrix(check1, row_size);

    // A multiplication by a plaintext at the lower level, and a second
    // mod_switch to the lowest level.
    std::vector<uint64_t> message2(poly_modulus_degree, 3ULL);
    heongpu::Plaintext<Scheme> P3(context);
    encoder.encode(P3, message2);

    heongpu::Ciphertext<Scheme> C2(context);
    std::cout << "Multiply ciphertext with plaintext." << std::endl;
    operators.multiply_plain(C1, P3, C2);
    operators.mod_switch_inplace(C2);

    // Additions need the same level; the correction factors are taken care
    // of.
    std::cout << "Add ciphertext to itself." << std::endl;
    operators.add_inplace(C2, C2);
    std::cout << "Result: " << C2 << std::endl;
    std::cout << "Noise budget: " << decryptor.remainder_noise_budget(C2)
              << " bits" << std::endl;

    heongpu::Plaintext<Scheme> P4(context);
    decryptor.decrypt(P4, C2);
    std::vector<uint64_t> check2;
    encoder.decode(check2, P4);

    //  [6,   864,   3174, 5766,  384, 384, ...,  384]
    //  [294, 17496, 216,  60000, 384, 384, ...,  384]
    std::cout << "Check result2:" << std::endl;
    display_matrix(check2, row_size);

    return EXIT_SUCCESS;
}
