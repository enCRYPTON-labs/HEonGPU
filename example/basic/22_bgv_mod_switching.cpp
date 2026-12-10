// Copyright 2024-2026 Alişah Özcan
// Copyright 2026 enCRYPTON-Labs
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#include <heongpu/heongpu.hpp>
#include "../example_util.h"

// Set up HE Scheme
constexpr auto Scheme = heongpu::Scheme::BGV;

// The levels of BGV: mod_switch and mod_drop, the correction factor, and
// operands of different levels.
int main(int argc, char* argv[])
{
    heongpu::HEParams<Scheme> params;
    params.multiplicative_depth = 4;
    params.plain_modulus_bit_size = 20;
    heongpu::HEParameterSet<Scheme> parameters = params.generate();
    std::cout << parameters << std::endl;

    heongpu::HEContext<Scheme> context = parameters.make_context();
    context->generate();
    const int poly_modulus_degree = context->get_poly_modulus_degree();
    const uint64_t t = context->get_plain_modulus().value;

    heongpu::HEKeyGenerator<Scheme> keygen(context);
    auto secret_key = keygen.secret_key();
    auto public_key = keygen.public_key(secret_key);
    auto relin_key = keygen.relin_key(secret_key);
    heongpu::HEEncoder<Scheme> encoder(context);
    heongpu::HEEncryptor<Scheme> encryptor(context, public_key);
    heongpu::HEDecryptor<Scheme> decryptor(context, secret_key);
    heongpu::HEArithmeticOperator<Scheme> operators(context, encoder);

    std::vector<uint64_t> xs(poly_modulus_degree);
    for (int i = 0; i < poly_modulus_degree; i++)
    {
        xs[i] = i % 10;
    }
    auto x = encryptor.encrypt(encoder.encode(xs));

    // mod_switch divides a ciphertext by the last prime of its modulus: the
    // noise shrinks with the modulus, down to about the noise of a fresh
    // ciphertext, and the budget stays. mod_drop drops the prime without
    // dividing: the noise stays and the budget shrinks by the bits of the
    // prime. A fresh ciphertext already has the smallest noise, so both give
    // it the same budget; a product shows the difference.
    std::cout << "Fresh x: " << decryptor.remainder_noise_budget(x) << " bits"
              << std::endl;
    auto product = operators.multiply_relinearize(x, x, relin_key);
    std::cout << "x^2 before switching: "
              << decryptor.remainder_noise_budget(product) << " bits"
              << std::endl;
    auto switched = operators.mod_switch(product);
    auto dropped = operators.mod_drop(product);
    std::cout << "  mod_switch: " << decryptor.remainder_noise_budget(switched)
              << " bits, correction factor " << switched.correction_factor()
              << std::endl;
    std::cout << "  mod_drop:   " << decryptor.remainder_noise_budget(dropped)
              << " bits, correction factor " << dropped.correction_factor()
              << std::endl;

    // x^4 with a mod_switch after each multiplication: the budget of a
    // product returns to that of a fresh ciphertext at each level.
    std::cout << "x^4, one level per multiplication:" << std::endl;
    auto x2 = operators.multiply_relinearize_mod_switch(x, x, relin_key);
    std::cout << "  x^2: " << x2 << ", " << decryptor.remainder_noise_budget(x2)
              << " bits" << std::endl;
    auto x4 = operators.multiply_relinearize_mod_switch(x2, x2, relin_key);
    std::cout << "  x^4: " << x4 << ", " << decryptor.remainder_noise_budget(x4)
              << " bits" << std::endl;

    // x^4 + x needs both at the same level. mod_switch_to brings x down to
    // the level of x^4 and gives it the correction factor of x^4, so that
    // the addition needs no balancing of the correction factors, which
    // would cost noise budget.
    heongpu::Ciphertext<Scheme> x_low(context);
    operators.mod_switch_to(x, x_low, x4.depth(), x4.correction_factor());
    auto sum = operators.add(x4, x_low);
    std::cout << "x^4 + x: " << sum << ", "
              << decryptor.remainder_noise_budget(sum) << " bits" << std::endl;

    std::vector<uint64_t> result;
    encoder.decode(result, decryptor.decrypt(sum));
    bool correct = true;
    for (int i = 0; i < poly_modulus_degree; i++)
    {
        uint64_t v = xs[i];
        correct = correct && (result[i] == (v * v * v * v + v) % t);
    }
    std::cout << "First slots:" << std::endl;
    display_vector(result);
    std::cout << "Correct: " << (correct ? "yes" : "no") << std::endl;

    return EXIT_SUCCESS;
}
