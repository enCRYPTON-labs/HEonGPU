// Copyright 2024-2026 Alişah Özcan
// Copyright 2026 enCRYPTON-Labs
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#include <heongpu/heongpu.hpp>
#include "../example_util.h"

// Set up HE Scheme
constexpr auto Scheme = heongpu::Scheme::BGV;

// Logic gates on bits, 0 or 1, in the slots of BGV ciphertexts.
int main(int argc, char* argv[])
{
    heongpu::HEParams<Scheme> params;
    params.multiplicative_depth = 2;
    params.plain_modulus_bit_size = 20;
    heongpu::HEContext<Scheme> context = params.make_context();
    context->generate();
    const int poly_modulus_degree = context->get_poly_modulus_degree();

    heongpu::HEKeyGenerator<Scheme> keygen(context);
    auto secret_key = keygen.secret_key();
    auto public_key = keygen.public_key(secret_key);
    auto relin_key = keygen.relin_key(secret_key);
    heongpu::HEEncoder<Scheme> encoder(context);
    heongpu::HEEncryptor<Scheme> encryptor(context, public_key);
    heongpu::HEDecryptor<Scheme> decryptor(context, secret_key);
    heongpu::HELogicOperator<Scheme> logic(context, encoder);
    heongpu::HEArithmeticOperator<Scheme> operators(context, encoder);

    std::vector<uint64_t> a(poly_modulus_degree), b(poly_modulus_degree);
    for (int i = 0; i < poly_modulus_degree; i++)
    {
        a[i] = i % 2;
        b[i] = (i / 2) % 2;
    }
    std::cout << "a: ";
    display_vector(a);
    std::cout << "b: ";
    display_vector(b);

    auto ea = encryptor.encrypt(encoder.encode(a));
    auto eb = encryptor.encrypt(encoder.encode(b));

    auto show = [&](const char* name, heongpu::Ciphertext<Scheme>& ciphertext)
    {
        std::vector<uint64_t> result;
        encoder.decode(result, decryptor.decrypt(ciphertext));
        std::cout << name << ": ";
        display_vector(result);
    };

    // A gate of two ciphertexts uses one multiplication; mod_switch then
    // brings the noise of the result down for the next gate.
    heongpu::Ciphertext<Scheme> result(context);
    logic.AND(ea, eb, result, relin_key);
    show("AND", result);
    logic.OR(ea, eb, result, relin_key);
    show("OR", result);
    logic.XOR(ea, eb, result, relin_key);
    show("XOR", result);
    logic.NAND(ea, eb, result, relin_key);
    show("NAND", result);
    logic.NOR(ea, eb, result, relin_key);
    show("NOR", result);
    logic.XNOR(ea, eb, result, relin_key);
    show("XNOR", result);
    logic.NOT(ea, result);
    show("NOT a", result);

    // (a XOR b) AND b, with a mod_switch between the gates; the operands of
    // a gate need the same level.
    logic.XOR(ea, eb, result, relin_key);
    operators.mod_switch_inplace(result);
    heongpu::Ciphertext<Scheme> eb_low(context);
    operators.mod_switch_to(eb, eb_low, result.depth(),
                            result.correction_factor());
    logic.AND_inplace(result, eb_low, relin_key);
    show("(a XOR b) AND b", result);

    // A gate with a plaintext.
    auto pb = encoder.encode(b);
    logic.OR(ea, pb, result);
    show("a OR b (plaintext b)", result);

    return EXIT_SUCCESS;
}
