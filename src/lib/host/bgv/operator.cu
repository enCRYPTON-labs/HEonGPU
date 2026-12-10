// Copyright 2024-2026 Alişah Özcan
// Copyright 2026 enCRYPTON-Labs
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#include <heongpu/host/bgv/operator.cuh>
#include <cmath>

namespace heongpu
{
    __host__
    HEOperator<Scheme::BGV>::HEOperator(HEContext<Scheme::BGV> context,
                                        HEEncoder<Scheme::BGV>& encoder)
    {
        if (!context || !context->context_generated_)
        {
            throw StateError(
                "HEContext is not generated! Create the "
                "context with GenHEContext and call generate() before "
                "using it.");
        }

        context_ = std::move(context);
        encoding_location_ = encoder.encoding_location_;
    }

    HEOperator<Scheme::BGV>::BalancedFactors
    HEOperator<Scheme::BGV>::balance_correction_factors(
        Data64 correction_factor1, Data64 correction_factor2) const
    {
        const Modulus64 plain_mod = context_->plain_modulus_;
        const Data64 t = plain_mod.value;
        auto centered_size = [t](Data64 x)
        { return (x > (t >> 1)) ? t - x : x; };

        // factor1 = ratio * factor2 (mod t) for every pair below, with
        // ratio = correction_factor2 / correction_factor1.
        const Data64 ratio =
            OPERATOR64::mult(OPERATOR64::modinv(correction_factor1, plain_mod),
                             correction_factor2, plain_mod);
        BalancedFactors best{correction_factor2, ratio, 1};
        Data64 best_size = centered_size(ratio) + 1;

        // The remainders a and coefficients b of the extended Euclidean
        // algorithm on (t, ratio) keep a = b * ratio (mod t).
        int64_t previous_a = static_cast<int64_t>(t);
        int64_t previous_b = 0;
        int64_t a = static_cast<int64_t>(ratio);
        int64_t b = 1;
        while (a != 0)
        {
            const int64_t quotient = previous_a / a;
            const int64_t next_a = previous_a - quotient * a;
            const int64_t next_b = previous_b - quotient * b;
            previous_a = a;
            previous_b = b;
            a = next_a;
            b = next_b;
            if (a == 0)
            {
                break;
            }

            const Data64 factor1 = static_cast<Data64>(a) % t;
            const Data64 factor2 =
                (b >= 0) ? static_cast<Data64>(b) % t
                         : (t - (static_cast<Data64>(-b) % t)) % t;
            const Data64 size = centered_size(factor1) + centered_size(factor2);
            if (size < best_size)
            {
                best_size = size;
                best = {
                    OPERATOR64::mult(factor1, correction_factor1, plain_mod),
                    factor1, factor2};
            }
        }
        return best;
    }

    __host__ void HEOperator<Scheme::BGV>::add_sub(
        const Ciphertext<Scheme::BGV>& input1,
        const Ciphertext<Scheme::BGV>& input2, Ciphertext<Scheme::BGV>& output,
        bool subtract, const ExecutionOptions& options)
    {
        input1.validate_context(context_);
        input2.validate_context(context_);

        if (input1.depth_ != input2.depth_)
        {
            throw LevelMismatchError(error_message(
                "Ciphertexts leveled are not equal (depth ", input1.depth_,
                " and ", input2.depth_,
                ")! Use mod_switch or mod_drop to bring both operands to the "
                "same depth."));
        }

        if (input1.relinearization_required_ !=
            input2.relinearization_required_)
        {
            throw std::invalid_argument("Ciphertexts can not be added because "
                                        "ciphertext sizes have to be equal!");
        }

        const int cipher_size = input1.relinearization_required_ ? 3 : 2;
        const int depth = input1.depth_;
        const int count = context_->Q_size - depth;

        if (input1.memory_size() < (cipher_size * context_->n * count) ||
            input2.memory_size() < (cipher_size * context_->n * count))
        {
            throw ParameterError(error_message(
                "Invalid Ciphertexts size! Expected at least ",
                (cipher_size * context_->n * count),
                " coefficients per ciphertext, got ", input1.memory_size(),
                " and ", input2.memory_size(), "."));
        }

        const bool balanced =
            input1.correction_factor_ != input2.correction_factor_;
        const BalancedFactors factors =
            balanced ? balance_correction_factors(input1.correction_factor_,
                                                  input2.correction_factor_)
                     : BalancedFactors{input1.correction_factor_, 1, 1};

        input_storage_manager(
            input1,
            [&](Ciphertext<Scheme::BGV>& input1_)
            {
                input_storage_manager(
                    input2,
                    [&](Ciphertext<Scheme::BGV>& input2_)
                    {
                        output_storage_manager(
                            output,
                            [&](Ciphertext<Scheme::BGV>& output_)
                            {
                                DeviceVector<Data64> output_memory(
                                    (cipher_size * context_->n * count),
                                    options.stream_);

                                const dim3 grid((context_->n >> 8), count,
                                                cipher_size);
                                if (balanced)
                                {
                                    addition_scaled_bgv<<<grid, 256, 0,
                                                          options.stream_>>>(
                                        input1_.data(), input2_.data(),
                                        output_memory.data(),
                                        context_->modulus_->data(),
                                        factors.factor1, factors.factor2,
                                        context_->plain_modulus_.value,
                                        subtract, context_->n_power);
                                }
                                else if (subtract)
                                {
                                    substraction<<<grid, 256, 0,
                                                   options.stream_>>>(
                                        input1_.data(), input2_.data(),
                                        output_memory.data(),
                                        context_->modulus_->data(),
                                        context_->n_power);
                                }
                                else
                                {
                                    addition<<<grid, 256, 0, options.stream_>>>(
                                        input1_.data(), input2_.data(),
                                        output_memory.data(),
                                        context_->modulus_->data(),
                                        context_->n_power);
                                }
                                HEONGPU_CUDA_CHECK(cudaGetLastError());

                                output_.scheme_ = context_->scheme_;
                                output_.context_id_ = context_->context_id_;
                                output_.ring_size_ = context_->n;
                                output_.coeff_modulus_count_ = context_->Q_size;
                                output_.cipher_size_ = cipher_size;
                                output_.depth_ = depth;
                                output_.in_ntt_domain_ = true;
                                output_.correction_factor_ =
                                    factors.correction_factor;
                                output_.relinearization_required_ =
                                    input1_.relinearization_required_;
                                output_.ciphertext_generated_ = true;

                                output_.memory_set(std::move(output_memory));
                            },
                            options);
                    },
                    options, (&input2 == &output));
            },
            options, (&input1 == &output));
    }

    __host__ void
    HEOperator<Scheme::BGV>::add(const Ciphertext<Scheme::BGV>& input1,
                                 const Ciphertext<Scheme::BGV>& input2,
                                 Ciphertext<Scheme::BGV>& output,
                                 const ExecutionOptions& options)
    {
        add_sub(input1, input2, output, false, options);
    }

    __host__ void
    HEOperator<Scheme::BGV>::sub(const Ciphertext<Scheme::BGV>& input1,
                                 const Ciphertext<Scheme::BGV>& input2,
                                 Ciphertext<Scheme::BGV>& output,
                                 const ExecutionOptions& options)
    {
        add_sub(input1, input2, output, true, options);
    }

    __host__ void
    HEOperator<Scheme::BGV>::negate(const Ciphertext<Scheme::BGV>& input1,
                                    Ciphertext<Scheme::BGV>& output,
                                    const ExecutionOptions& options)
    {
        input1.validate_context(context_);

        const int cipher_size = input1.relinearization_required_ ? 3 : 2;
        const int depth = input1.depth_;
        const int count = context_->Q_size - depth;

        if (input1.memory_size() < (cipher_size * context_->n * count))
        {
            throw ParameterError(error_message(
                "Invalid Ciphertexts size! Expected at least ",
                (cipher_size * context_->n * count), " coefficients, got ",
                input1.memory_size(), "."));
        }

        input_storage_manager(
            input1,
            [&](Ciphertext<Scheme::BGV>& input1_)
            {
                output_storage_manager(
                    output,
                    [&](Ciphertext<Scheme::BGV>& output_)
                    {
                        DeviceVector<Data64> output_memory(
                            (cipher_size * context_->n * count),
                            options.stream_);

                        negation<<<dim3((context_->n >> 8), count, cipher_size),
                                   256, 0, options.stream_>>>(
                            input1_.data(), output_memory.data(),
                            context_->modulus_->data(), context_->n_power);
                        HEONGPU_CUDA_CHECK(cudaGetLastError());

                        output_.scheme_ = context_->scheme_;
                        output_.context_id_ = context_->context_id_;
                        output_.ring_size_ = context_->n;
                        output_.coeff_modulus_count_ = context_->Q_size;
                        output_.cipher_size_ = cipher_size;
                        output_.depth_ = depth;
                        output_.in_ntt_domain_ = true;
                        output_.correction_factor_ = input1_.correction_factor_;
                        output_.relinearization_required_ =
                            input1_.relinearization_required_;
                        output_.ciphertext_generated_ = true;

                        output_.memory_set(std::move(output_memory));
                    },
                    options);
            },
            options, (&input1 == &output));
    }

    void HEOperator<Scheme::BGV>::validate_plaintext(
        const Plaintext<Scheme::BGV>& plain) const
    {
        plain.validate_context(context_);
        if (!plain.plaintext_generated_)
        {
            throw StateError("Plaintext is not generated! Encode into it or "
                             "load it before using it.");
        }
        const int expected = plain.in_ntt_domain_
                                 ? (context_->n * context_->Q_size)
                                 : context_->n;
        if (plain.memory_size() < expected)
        {
            throw ParameterError(error_message(
                "Invalid Plaintext size! Expected at least ", expected,
                " coefficients, got ", plain.memory_size(), "."));
        }
    }

    __host__ const Data64*
    HEOperator<Scheme::BGV>::plain_ntt(const Plaintext<Scheme::BGV>& plain,
                                       DeviceVector<Data64>& storage, int count,
                                       cudaStream_t stream)
    {
        if (plain.in_ntt_domain_)
        {
            return plain.data();
        }
        storage = DeviceVector<Data64>(context_->n * count, stream);
        plain_lift_ntt(plain.data(), 1, storage.data(),
                       context_->ntt_table_->data(), context_->modulus_->data(),
                       context_->plain_modulus_, count, context_->n_power,
                       stream);
        return storage.data();
    }

    __host__ void HEOperator<Scheme::BGV>::add_sub_plain(
        const Ciphertext<Scheme::BGV>& input1,
        const Plaintext<Scheme::BGV>& input2, Ciphertext<Scheme::BGV>& output,
        bool subtract, const ExecutionOptions& options)
    {
        input1.validate_context(context_);
        validate_plaintext(input2);

        const int cipher_size = input1.relinearization_required_ ? 3 : 2;
        const int depth = input1.depth_;
        const int count = context_->Q_size - depth;

        if (input1.memory_size() < (cipher_size * context_->n * count))
        {
            throw ParameterError(error_message(
                "Invalid Ciphertexts size! Expected at least ",
                (cipher_size * context_->n * count), " coefficients, got ",
                input1.memory_size(), "."));
        }

        input_storage_manager(
            input1,
            [&](Ciphertext<Scheme::BGV>& input1_)
            {
                input_storage_manager(
                    input2,
                    [&](Plaintext<Scheme::BGV>& input2_)
                    {
                        output_storage_manager(
                            output,
                            [&](Ciphertext<Scheme::BGV>& output_)
                            {
                                DeviceVector<Data64> lifted;
                                const Data64* plain = plain_ntt(
                                    input2_, lifted, count, options.stream_);

                                DeviceVector<Data64> output_memory(
                                    (cipher_size * context_->n * count),
                                    options.stream_);

                                // m * correction factor, so that the result
                                // keeps the correction factor of input1.
                                addition_plain_scaled_bgv<<<
                                    dim3((context_->n >> 8), count,
                                         cipher_size),
                                    256, 0, options.stream_>>>(
                                    input1_.data(), const_cast<Data64*>(plain),
                                    output_memory.data(),
                                    context_->modulus_->data(),
                                    input1_.correction_factor_,
                                    context_->plain_modulus_.value, subtract,
                                    context_->n_power);
                                HEONGPU_CUDA_CHECK(cudaGetLastError());

                                output_.scheme_ = context_->scheme_;
                                output_.context_id_ = context_->context_id_;
                                output_.ring_size_ = context_->n;
                                output_.coeff_modulus_count_ = context_->Q_size;
                                output_.cipher_size_ = cipher_size;
                                output_.depth_ = depth;
                                output_.in_ntt_domain_ = true;
                                output_.correction_factor_ =
                                    input1_.correction_factor_;
                                output_.relinearization_required_ =
                                    input1_.relinearization_required_;
                                output_.ciphertext_generated_ = true;

                                output_.memory_set(std::move(output_memory));
                            },
                            options);
                    },
                    options, false);
            },
            options, (&input1 == &output));
    }

    __host__ void
    HEOperator<Scheme::BGV>::add_plain(const Ciphertext<Scheme::BGV>& input1,
                                       const Plaintext<Scheme::BGV>& input2,
                                       Ciphertext<Scheme::BGV>& output,
                                       const ExecutionOptions& options)
    {
        add_sub_plain(input1, input2, output, false, options);
    }

    __host__ void
    HEOperator<Scheme::BGV>::sub_plain(const Ciphertext<Scheme::BGV>& input1,
                                       const Plaintext<Scheme::BGV>& input2,
                                       Ciphertext<Scheme::BGV>& output,
                                       const ExecutionOptions& options)
    {
        add_sub_plain(input1, input2, output, true, options);
    }

    __host__ void HEOperator<Scheme::BGV>::multiply_plain(
        const Ciphertext<Scheme::BGV>& input1,
        const Plaintext<Scheme::BGV>& input2, Ciphertext<Scheme::BGV>& output,
        const ExecutionOptions& options)
    {
        input1.validate_context(context_);
        validate_plaintext(input2);

        const int cipher_size = input1.relinearization_required_ ? 3 : 2;
        const int depth = input1.depth_;
        const int count = context_->Q_size - depth;

        if (input1.memory_size() < (cipher_size * context_->n * count))
        {
            throw ParameterError(error_message(
                "Invalid Ciphertexts size! Expected at least ",
                (cipher_size * context_->n * count), " coefficients, got ",
                input1.memory_size(), "."));
        }

        input_storage_manager(
            input1,
            [&](Ciphertext<Scheme::BGV>& input1_)
            {
                input_storage_manager(
                    input2,
                    [&](Plaintext<Scheme::BGV>& input2_)
                    {
                        output_storage_manager(
                            output,
                            [&](Ciphertext<Scheme::BGV>& output_)
                            {
                                DeviceVector<Data64> lifted;
                                const Data64* plain = plain_ntt(
                                    input2_, lifted, count, options.stream_);

                                DeviceVector<Data64> output_memory(
                                    (cipher_size * context_->n * count),
                                    options.stream_);

                                cipherplain_kernel<<<dim3((context_->n >> 8),
                                                          count, cipher_size),
                                                     256, 0, options.stream_>>>(
                                    input1_.data(), const_cast<Data64*>(plain),
                                    output_memory.data(),
                                    context_->modulus_->data(),
                                    context_->n_power, count);
                                HEONGPU_CUDA_CHECK(cudaGetLastError());

                                output_.scheme_ = context_->scheme_;
                                output_.context_id_ = context_->context_id_;
                                output_.ring_size_ = context_->n;
                                output_.coeff_modulus_count_ = context_->Q_size;
                                output_.cipher_size_ = cipher_size;
                                output_.depth_ = depth;
                                output_.in_ntt_domain_ = true;
                                output_.correction_factor_ =
                                    input1_.correction_factor_;
                                output_.relinearization_required_ =
                                    input1_.relinearization_required_;
                                output_.ciphertext_generated_ = true;

                                output_.memory_set(std::move(output_memory));
                            },
                            options);
                    },
                    options, false);
            },
            options, (&input1 == &output));
    }

    int HEOperator<Scheme::BGV>::mod_switch_table_location(int depth) const
    {
        int counter = context_->Q_size - 1;
        int location = 0;
        for (int i = 0; i < depth; i++)
        {
            location += counter;
            counter--;
        }
        return location;
    }

    __host__ void
    HEOperator<Scheme::BGV>::mod_switch(const Ciphertext<Scheme::BGV>& input1,
                                        Ciphertext<Scheme::BGV>& output,
                                        const ExecutionOptions& options)
    {
        input1.validate_context(context_);

        if (input1.relinearization_required_)
        {
            throw std::invalid_argument(
                "Ciphertext has three components! Relinearize it before "
                "switching its modulus.");
        }

        const int depth = input1.depth_;
        if (depth >= (context_->Q_size - 1))
        {
            throw LevelMismatchError(
                "Ciphertext is at the lowest level! Its modulus can not be "
                "switched.");
        }

        const int count = context_->Q_size - depth;
        const int location = mod_switch_table_location(depth);

        input_storage_manager(
            input1,
            [&](Ciphertext<Scheme::BGV>& input1_)
            {
                output_storage_manager(
                    output,
                    [&](Ciphertext<Scheme::BGV>& output_)
                    {
                        DeviceVector<Data64> output_memory(
                            2 * context_->n * (count - 1), options.stream_);
                        DeviceVector<Data64> temp(2 * context_->n * count,
                                                  options.stream_);

                        // t * ((t^-1 * input) divided by the last prime), see
                        // divide_round_lastq_ntt.
                        divide_round_lastq_ntt(
                            input1_.data(), nullptr, nullptr, nullptr,
                            output_memory.data(), temp.data(),
                            context_->ntt_table_->data(),
                            context_->intt_table_->data(),
                            context_->modulus_->data(),
                            context_->n_t_inverse_->data(),
                            context_->rescaled_half_->data() + depth,
                            context_->rescaled_half_mod_->data() + location,
                            context_->rescaled_last_q_modinv_->data() +
                                location,
                            count - 1, 1, 0, count - 1, count, 0, 0,
                            context_->n_power, options.stream_,
                            context_->plain_modulus_.value);

                        const Data64 correction_factor = OPERATOR64::mult(
                            input1_.correction_factor_,
                            context_->prime_inverse_mod_t_[count - 1],
                            context_->plain_modulus_);

                        output_.scheme_ = context_->scheme_;
                        output_.context_id_ = context_->context_id_;
                        output_.ring_size_ = context_->n;
                        output_.coeff_modulus_count_ = context_->Q_size;
                        output_.cipher_size_ = 2;
                        output_.depth_ = depth + 1;
                        output_.in_ntt_domain_ = true;
                        output_.correction_factor_ = correction_factor;
                        output_.relinearization_required_ = false;
                        output_.ciphertext_generated_ = true;

                        output_.memory_set(std::move(output_memory));
                    },
                    options);
            },
            options, (&input1 == &output));
    }

    __host__ void
    HEOperator<Scheme::BGV>::mod_drop(const Ciphertext<Scheme::BGV>& input1,
                                      Ciphertext<Scheme::BGV>& output,
                                      const ExecutionOptions& options)
    {
        input1.validate_context(context_);

        const int depth = input1.depth_;
        if (depth >= (context_->Q_size - 1))
        {
            throw LevelMismatchError(
                "Ciphertext is at the lowest level! Its modulus can not be "
                "dropped.");
        }

        const int cipher_size = input1.relinearization_required_ ? 3 : 2;
        const int count = context_->Q_size - depth;

        input_storage_manager(
            input1,
            [&](Ciphertext<Scheme::BGV>& input1_)
            {
                output_storage_manager(
                    output,
                    [&](Ciphertext<Scheme::BGV>& output_)
                    {
                        DeviceVector<Data64> output_memory(
                            cipher_size * context_->n * (count - 1),
                            options.stream_);

                        global_memory_replace_offset_kernel<<<
                            dim3((context_->n >> 8), count - 1, cipher_size),
                            256, 0, options.stream_>>>(
                            input1_.data(), output_memory.data(), count,
                            context_->n_power);
                        HEONGPU_CUDA_CHECK(cudaGetLastError());

                        output_.scheme_ = context_->scheme_;
                        output_.context_id_ = context_->context_id_;
                        output_.ring_size_ = context_->n;
                        output_.coeff_modulus_count_ = context_->Q_size;
                        output_.cipher_size_ = cipher_size;
                        output_.depth_ = depth + 1;
                        output_.in_ntt_domain_ = true;
                        output_.correction_factor_ = input1_.correction_factor_;
                        output_.relinearization_required_ =
                            input1_.relinearization_required_;
                        output_.ciphertext_generated_ = true;

                        output_.memory_set(std::move(output_memory));
                    },
                    options);
            },
            options, (&input1 == &output));
    }

    __host__ void HEOperator<Scheme::BGV>::mod_switch_to(
        const Ciphertext<Scheme::BGV>& input1, Ciphertext<Scheme::BGV>& output,
        int depth, Data64 correction_factor, const ExecutionOptions& options)
    {
        input1.validate_context(context_);

        if ((depth < input1.depth_) || (depth >= context_->Q_size))
        {
            throw LevelMismatchError(error_message(
                "Invalid depth ", depth, "! Expected ", input1.depth_, " to ",
                context_->Q_size - 1, " for a ciphertext of depth ",
                input1.depth_, "."));
        }
        if (correction_factor >= context_->plain_modulus_.value)
        {
            throw ParameterError(error_message(
                "Invalid correction factor ", correction_factor,
                "! Expected 0 to ", context_->plain_modulus_.value - 1, "."));
        }
        if ((correction_factor != 0) && (depth == input1.depth_) &&
            (correction_factor != input1.correction_factor_))
        {
            throw LevelMismatchError(
                "The correction factor can only be changed with at least one "
                "mod_switch!");
        }

        const Modulus64 plain_mod = context_->plain_modulus_;
        Ciphertext<Scheme::BGV> current = input1;
        if ((correction_factor != 0) && (depth > input1.depth_))
        {
            // The correction factor the switches give, and the constant that
            // makes it correction_factor.
            Data64 switched = input1.correction_factor_;
            for (int d = input1.depth_; d < depth; d++)
            {
                switched = OPERATOR64::mult(
                    switched,
                    context_->prime_inverse_mod_t_[context_->Q_size - 1 - d],
                    plain_mod);
            }
            const Data64 constant = OPERATOR64::mult(
                correction_factor, OPERATOR64::modinv(switched, plain_mod),
                plain_mod);
            if (constant != 1)
            {
                const int cipher_size =
                    current.relinearization_required_ ? 3 : 2;
                const int count = context_->Q_size - current.depth_;
                input_storage_manager(
                    current,
                    [&](Ciphertext<Scheme::BGV>& current_)
                    {
                        addition_scaled_bgv<<<dim3((context_->n >> 8), count,
                                                   cipher_size),
                                              256, 0, options.stream_>>>(
                            current_.data(), current_.data(), current_.data(),
                            context_->modulus_->data(), constant, 0,
                            plain_mod.value, false, context_->n_power);
                        HEONGPU_CUDA_CHECK(cudaGetLastError());
                        current_.correction_factor_ = OPERATOR64::mult(
                            current_.correction_factor_, constant, plain_mod);
                    },
                    options, true);
            }
        }

        while (current.depth_ < depth)
        {
            mod_switch_inplace(current, options);
        }
        output = std::move(current);
    }

    __host__ void HEOperator<Scheme::BGV>::transform_to_ntt(
        const Plaintext<Scheme::BGV>& input1, Plaintext<Scheme::BGV>& output,
        const ExecutionOptions& options)
    {
        validate_plaintext(input1);
        if (input1.in_ntt_domain_)
        {
            if (&input1 != &output)
            {
                output = input1;
            }
            return;
        }

        input_storage_manager(
            input1,
            [&](Plaintext<Scheme::BGV>& input1_)
            {
                output_storage_manager(
                    output,
                    [&](Plaintext<Scheme::BGV>& output_)
                    {
                        DeviceVector<Data64> output_memory(
                            context_->n * context_->Q_size, options.stream_);
                        plain_lift_ntt(input1_.data(), 1, output_memory.data(),
                                       context_->ntt_table_->data(),
                                       context_->modulus_->data(),
                                       context_->plain_modulus_,
                                       context_->Q_size, context_->n_power,
                                       options.stream_);

                        output_.scheme_ = context_->scheme_;
                        output_.context_id_ = context_->context_id_;
                        output_.plain_size_ = context_->n * context_->Q_size;
                        output_.in_ntt_domain_ = true;
                        output_.plaintext_generated_ = true;

                        output_.memory_set(std::move(output_memory));
                    },
                    options);
            },
            options, (&input1 == &output));
    }

    __host__ void
    HEOperator<Scheme::BGV>::decompose_ntt_bgv(const Data64* c1, Data64* digits,
                                               int depth, bool last_stage,
                                               cudaStream_t stream)
    {
        const int count = context_->Q_size - depth;
        const int rns_count = context_->Q_prime_size - depth;
        const int d = context_->d_leveled->operator[](depth);

        DecompositionTables tables;
        if (context_->P_size > 1)
        {
            tables.base_change_matrix =
                context_->base_change_matrix_D_to_Qtilda_leveled->at(depth)
                    .data();
            tables.base_change_matrix_shoup =
                context_->base_change_matrix_D_to_Qtilda_leveled_shoup
                    ->at(depth)
                    .data();
            tables.Mi_inv =
                context_->Mi_inv_D_to_Qtilda_leveled->at(depth).data();
            tables.prod = context_->prod_D_to_Qtilda_leveled->at(depth).data();
            tables.prod_shoup =
                context_->prod_D_to_Qtilda_leveled_shoup->at(depth).data();
            tables.I_j = context_->I_j_leveled->at(depth).data();
            tables.I_location = context_->I_location_leveled->at(depth).data();
        }
        decompose_ntt(c1, digits, context_->ntt_table_->data(),
                      context_->modulus_->data(), tables, d, count, rns_count,
                      depth, last_stage, context_->n_power, stream);
    }

    __host__ void HEOperator<Scheme::BGV>::multiply_accumulate_bgv(
        const Data64* digits, bool digits_complete, const Data64* key,
        Data64* output, int depth, cudaStream_t stream)
    {
        const int first_rns_count = context_->Q_prime_size;
        const int rns_count = context_->Q_prime_size - depth;
        const int count = context_->Q_size - depth;
        const int d = context_->d_leveled->operator[](depth);

        if (!digits_complete)
        {
            keyswitch_multiply_accumulate_ntt(
                digits, key, output, context_->ntt_table_->data(),
                context_->intt_table_->data(), context_->modulus_->data(), d,
                count, rns_count, depth, first_rns_count, false, false,
                context_->n_power, stream);
            return;
        }

        keyswitch_multiply_accumulate_leveled_kernel<<<
            dim3((context_->n >> 8), rns_count, 1), 256, 0, stream>>>(
            const_cast<Data64*>(digits), key, output,
            context_->modulus_->data(), first_rns_count, count, rns_count,
            d / 4, d % 4, depth, context_->n_power);
        HEONGPU_CUDA_CHECK(cudaGetLastError());
    }

    __host__ void HEOperator<Scheme::BGV>::mod_down_bgv(
        const Data64* accumulator, const Data64* ct, const Data64* ct2,
        Data64* output, int depth, int ct_components, int galois_elt_inverse,
        cudaStream_t stream)
    {
        const int count = context_->Q_size - depth;
        const int rns_count = context_->Q_prime_size - depth;

        DeviceVector<Data64> temp(2 * context_->n * rns_count, stream);
        divide_round_lastq_ntt(
            accumulator, nullptr, ct, ct2, output, temp.data(),
            context_->ntt_table_->data(), context_->intt_table_->data(),
            context_->modulus_->data(), context_->n_t_inverse_->data(),
            context_->half_p_->data(), context_->half_mod_->data(),
            context_->last_q_modinv_->data(), context_->Q_size,
            context_->P_size, context_->Q_prime_size, count, rns_count,
            ct_components, galois_elt_inverse, context_->n_power, stream,
            context_->plain_modulus_.value);
    }

    __host__ void
    HEOperator<Scheme::BGV>::multiply(const Ciphertext<Scheme::BGV>& input1,
                                      const Ciphertext<Scheme::BGV>& input2,
                                      Ciphertext<Scheme::BGV>& output,
                                      const ExecutionOptions& options)
    {
        input1.validate_context(context_);
        input2.validate_context(context_);

        if (input1.relinearization_required_ ||
            input2.relinearization_required_)
        {
            throw std::invalid_argument(
                "Ciphertexts can not be multiplied because of the "
                "non-linear part! Please use relinearization operation!");
        }

        if (input1.depth_ != input2.depth_)
        {
            throw LevelMismatchError(error_message(
                "Ciphertexts leveled are not equal (depth ", input1.depth_,
                " and ", input2.depth_,
                ")! Use mod_switch or mod_drop to bring both operands to the "
                "same depth."));
        }

        const int depth = input1.depth_;
        const int count = context_->Q_size - depth;

        if (input1.memory_size() < (2 * context_->n * count) ||
            input2.memory_size() < (2 * context_->n * count))
        {
            throw ParameterError(error_message(
                "Invalid Ciphertexts size! Expected at least ",
                (2 * context_->n * count), " coefficients per ciphertext, got ",
                input1.memory_size(), " and ", input2.memory_size(), "."));
        }

        const Data64 correction_factor = OPERATOR64::mult(
            input1.correction_factor_, input2.correction_factor_,
            context_->plain_modulus_);

        input_storage_manager(
            input1,
            [&](Ciphertext<Scheme::BGV>& input1_)
            {
                input_storage_manager(
                    input2,
                    [&](Ciphertext<Scheme::BGV>& input2_)
                    {
                        output_storage_manager(
                            output,
                            [&](Ciphertext<Scheme::BGV>& output_)
                            {
                                DeviceVector<Data64> output_memory(
                                    (3 * context_->n * count), options.stream_);

                                cross_multiplication<<<
                                    dim3((context_->n >> 8), count, 1), 256, 0,
                                    options.stream_>>>(
                                    input1_.data(), input2_.data(),
                                    output_memory.data(),
                                    context_->modulus_->data(),
                                    context_->n_power, count);
                                HEONGPU_CUDA_CHECK(cudaGetLastError());

                                output_.scheme_ = context_->scheme_;
                                output_.context_id_ = context_->context_id_;
                                output_.ring_size_ = context_->n;
                                output_.coeff_modulus_count_ = context_->Q_size;
                                output_.cipher_size_ = 3;
                                output_.depth_ = depth;
                                output_.in_ntt_domain_ = true;
                                output_.correction_factor_ = correction_factor;
                                output_.relinearization_required_ = true;
                                output_.ciphertext_generated_ = true;

                                output_.memory_set(std::move(output_memory));
                            },
                            options);
                    },
                    options, (&input2 == &output));
            },
            options, (&input1 == &output));
    }

    __host__ void HEOperator<Scheme::BGV>::relinearize_inplace(
        Ciphertext<Scheme::BGV>& input1, const Relinkey<Scheme::BGV>& relin_key,
        const ExecutionOptions& options)
    {
        input1.validate_context(context_);
        relin_key.validate_context(context_);

        if (!input1.relinearization_required_)
        {
            throw std::invalid_argument(
                "Ciphertexts can not use relinearization, since no "
                "non-linear part!");
        }

        const int depth = input1.depth_;
        const int count = context_->Q_size - depth;
        const int rns_count = context_->Q_prime_size - depth;

        if (input1.memory_size() < (3 * context_->n * count))
        {
            throw ParameterError(
                error_message("Invalid Ciphertexts size! Expected at least ",
                              (3 * context_->n * count), " coefficients, got ",
                              input1.memory_size(), "."));
        }

        input_storage_manager(
            input1,
            [&](Ciphertext<Scheme::BGV>& input1_)
            {
                const cudaStream_t stream = options.stream_;
                const int d = context_->d_leveled->operator[](depth);
                DeviceVector<Data64> temp((context_->n * count) +
                                              (context_->n * d * rns_count) +
                                              (2 * context_->n * rns_count),
                                          stream);
                Data64* c2 = temp.data();
                Data64* digits = c2 + (context_->n * count);
                Data64* accumulator = digits + (context_->n * d * rns_count);

                // c2 in coefficient form; c0 and c1 stay in the NTT domain.
                gpuntt::ntt_rns_configuration<Data64> cfg_intt = {
                    .n_power = context_->n_power,
                    .ntt_type = gpuntt::INVERSE,
                    .ntt_layout = gpuntt::PerPolynomial,
                    .reduction_poly = gpuntt::ReductionPolynomial::X_N_plus,
                    .mod_inverse = context_->n_inverse_->data(),
                    .stream = stream};
                gpuntt::GPU_INTT(
                    input1_.data() + (count << (context_->n_power + 1)), c2,
                    context_->intt_table_->data(), context_->modulus_->data(),
                    cfg_intt, count, count);

                decompose_ntt_bgv(c2, digits, depth, false, stream);

                std::optional<DeviceVector<Data64>> key_copy;
                if (relin_key.storage_type_ != storage_type::device)
                {
                    key_copy.emplace(relin_key.host_location_, stream);
                }
                multiply_accumulate_bgv(digits, false,
                                        key_copy ? key_copy->data()
                                                 : relin_key.data(),
                                        accumulator, depth, stream);

                DeviceVector<Data64> output_memory(2 * context_->n * count,
                                                   stream);
                mod_down_bgv(accumulator, input1_.data(), nullptr,
                             output_memory.data(), depth, 2, 0, stream);

                input1_.memory_set(std::move(output_memory));
                input1_.cipher_size_ = 2;
                input1_.relinearization_required_ = false;
            },
            options, true);
    }

    __host__ void HEOperator<Scheme::BGV>::multiply_relinearize(
        const Ciphertext<Scheme::BGV>& input1,
        const Ciphertext<Scheme::BGV>& input2, Ciphertext<Scheme::BGV>& output,
        const Relinkey<Scheme::BGV>& relin_key, const ExecutionOptions& options)
    {
        input1.validate_context(context_);
        input2.validate_context(context_);
        relin_key.validate_context(context_);

        if (input1.relinearization_required_ ||
            input2.relinearization_required_)
        {
            throw std::invalid_argument(
                "Ciphertexts can not be multiplied because of the "
                "non-linear part! Please use relinearization operation!");
        }

        if (input1.depth_ != input2.depth_)
        {
            throw LevelMismatchError(error_message(
                "Ciphertexts leveled are not equal (depth ", input1.depth_,
                " and ", input2.depth_,
                ")! Use mod_switch or mod_drop to bring both operands to the "
                "same depth."));
        }

        const int depth = input1.depth_;
        const int count = context_->Q_size - depth;
        const int rns_count = context_->Q_prime_size - depth;

        if (input1.memory_size() < (2 * context_->n * count) ||
            input2.memory_size() < (2 * context_->n * count))
        {
            throw ParameterError(error_message(
                "Invalid Ciphertexts size! Expected at least ",
                (2 * context_->n * count), " coefficients per ciphertext, got ",
                input1.memory_size(), " and ", input2.memory_size(), "."));
        }

        const Data64 correction_factor = OPERATOR64::mult(
            input1.correction_factor_, input2.correction_factor_,
            context_->plain_modulus_);

        input_storage_manager(
            input1,
            [&](Ciphertext<Scheme::BGV>& input1_)
            {
                input_storage_manager(
                    input2,
                    [&](Ciphertext<Scheme::BGV>& input2_)
                    {
                        output_storage_manager(
                            output,
                            [&](Ciphertext<Scheme::BGV>& output_)
                            {
                                const cudaStream_t stream = options.stream_;
                                const int d =
                                    context_->d_leveled->operator[](depth);
                                DeviceVector<Data64> temp(
                                    (context_->n * d * rns_count) +
                                        (2 * context_->n * rns_count),
                                    stream);
                                Data64* digits = temp.data();
                                Data64* accumulator =
                                    digits + (context_->n * d * rns_count);

                                // The c2 of the product stays in the
                                // accumulator until MultSum.
                                multiply_c2_intt(
                                    input1_.data(), input2_.data(), accumulator,
                                    context_->intt_table_->data(),
                                    context_->modulus_->data(),
                                    context_->n_inverse_->data(), count,
                                    context_->n_power, stream);
                                decompose_ntt_bgv(accumulator, digits, depth,
                                                  false, stream);

                                std::optional<DeviceVector<Data64>> key_copy;
                                if (relin_key.storage_type_ !=
                                    storage_type::device)
                                {
                                    key_copy.emplace(relin_key.host_location_,
                                                     stream);
                                }
                                multiply_accumulate_bgv(
                                    digits, false,
                                    key_copy ? key_copy->data()
                                             : relin_key.data(),
                                    accumulator, depth, stream);

                                // ModDown adds c0 and c1 of the product.
                                DeviceVector<Data64> output_memory(
                                    2 * context_->n * count, stream);
                                mod_down_bgv(
                                    accumulator, input1_.data(), input2_.data(),
                                    output_memory.data(), depth, 2, 0, stream);

                                output_.scheme_ = context_->scheme_;
                                output_.context_id_ = context_->context_id_;
                                output_.ring_size_ = context_->n;
                                output_.coeff_modulus_count_ = context_->Q_size;
                                output_.cipher_size_ = 2;
                                output_.depth_ = depth;
                                output_.in_ntt_domain_ = true;
                                output_.correction_factor_ = correction_factor;
                                output_.relinearization_required_ = false;
                                output_.ciphertext_generated_ = true;

                                output_.memory_set(std::move(output_memory));
                            },
                            options);
                    },
                    options, (&input2 == &output));
            },
            options, (&input1 == &output));
    }

    __host__ void HEOperator<Scheme::BGV>::multiply_relinearize_mod_switch(
        const Ciphertext<Scheme::BGV>& input1,
        const Ciphertext<Scheme::BGV>& input2, Ciphertext<Scheme::BGV>& output,
        const Relinkey<Scheme::BGV>& relin_key, const ExecutionOptions& options)
    {
        if (input1.depth_ >= (context_->Q_size - 1))
        {
            throw LevelMismatchError(
                "Ciphertext is at the lowest level! Its modulus can not be "
                "switched.");
        }
        multiply_relinearize(input1, input2, output, relin_key, options);
        mod_switch(output, output, options);
    }

    void HEOperator<Scheme::BGV>::validate_rotation_input(
        const Ciphertext<Scheme::BGV>& input1) const
    {
        input1.validate_context(context_);
        if (input1.relinearization_required_)
        {
            throw StateError("Ciphertext can not be rotated! "
                             "Relinearize it first.");
        }
        const int count = context_->Q_size - input1.depth_;
        if (input1.memory_size() < (2 * context_->n * count))
        {
            throw ParameterError(
                error_message("Invalid Ciphertexts size! Expected at least ",
                              (2 * context_->n * count), " coefficients, got ",
                              input1.memory_size(), "."));
        }
    }

    bool HEOperator<Scheme::BGV>::has_galois_key(
        const Galoiskey<Scheme::BGV>& galois_key, int galois_elt) const
    {
        if (galois_elt == galois_key.galois_elt_zero)
        {
            return (galois_key.storage_type_ == storage_type::device)
                       ? (galois_key.zero_device_location_.size() > 0)
                       : (galois_key.zero_host_location_.size() > 0);
        }
        return (galois_key.storage_type_ == storage_type::device)
                   ? (galois_key.device_location_.find(galois_elt) !=
                      galois_key.device_location_.end())
                   : (galois_key.host_location_.find(galois_elt) !=
                      galois_key.host_location_.end());
    }

    __host__ HEOperator<Scheme::BGV>::GaloisDecomposition
    HEOperator<Scheme::BGV>::decompose_for_galois(
        const Ciphertext<Scheme::BGV>& input1, cudaStream_t stream,
        bool complete)
    {
        const int depth = input1.depth_;
        const int count = context_->Q_size - depth;
        const int rns_count = context_->Q_prime_size - depth;
        const int d = context_->d_leveled->operator[](depth);

        GaloisDecomposition decomposition{
            DeviceVector<Data64>(context_->n * d * rns_count, stream),
            complete};

        gpuntt::ntt_rns_configuration<Data64> cfg_intt = {
            .n_power = context_->n_power,
            .ntt_type = gpuntt::INVERSE,
            .ntt_layout = gpuntt::PerPolynomial,
            .reduction_poly = gpuntt::ReductionPolynomial::X_N_plus,
            .mod_inverse = context_->n_inverse_->data(),
            .stream = stream};

        // c1 in coefficient form; c0 stays in the NTT domain.
        DeviceVector<Data64> c1_coefficients(context_->n * count, stream);
        gpuntt::GPU_INTT(const_cast<Data64*>(input1.data()) +
                             (count << context_->n_power),
                         c1_coefficients.data(), context_->intt_table_->data(),
                         context_->modulus_->data(), cfg_intt, count, count);

        decompose_ntt_bgv(c1_coefficients.data(), decomposition.digits.data(),
                          depth, complete, stream);

        return decomposition;
    }

    __host__ void HEOperator<Scheme::BGV>::apply_galois_decomposed(
        const Ciphertext<Scheme::BGV>& input1,
        GaloisDecomposition& decomposition, Ciphertext<Scheme::BGV>& output,
        const Galoiskey<Scheme::BGV>& galois_key, int galois_elt,
        cudaStream_t stream)
    {
        const int depth = input1.depth_;
        const int count = context_->Q_size - depth;
        const int rns_count = context_->Q_prime_size - depth;
        const bool column = (galois_elt == galois_key.galois_elt_zero);

        DeviceVector<Data64> output_memory(2 * context_->n * count, stream);
        DeviceVector<Data64> key_switched(2 * context_->n * rns_count, stream);

        std::optional<DeviceVector<Data64>> key_copy;
        const Data64* key;
        if (galois_key.storage_type_ != storage_type::device)
        {
            key_copy.emplace(column ? galois_key.zero_host_location_
                                    : galois_key.host_location_.at(galois_elt),
                             stream);
            key = key_copy->data();
        }
        else
        {
            key = column ? galois_key.c_data()
                         : galois_key.device_location_.at(galois_elt).data();
        }
        multiply_accumulate_bgv(decomposition.digits.data(),
                                decomposition.complete, key,
                                key_switched.data(), depth, stream);

        // ModDown, c0 and the automorphism in one pass.
        mod_down_bgv(key_switched.data(), input1.data(), nullptr,
                     output_memory.data(), depth, 1,
                     galois_elt_inverse(galois_elt, context_->n), stream);

        // Read before output is replaced, as output can be input1.
        const Data64 correction_factor = input1.correction_factor_;

        output.memory_set(std::move(output_memory));

        output.scheme_ = context_->scheme_;
        output.context_id_ = context_->context_id_;
        output.ring_size_ = context_->n;
        output.coeff_modulus_count_ = context_->Q_size;
        output.cipher_size_ = 2;
        output.depth_ = depth;
        output.in_ntt_domain_ = true;
        output.correction_factor_ = correction_factor;
        output.relinearization_required_ = false;
        output.ciphertext_generated_ = true;
    }

    __host__ void HEOperator<Scheme::BGV>::apply_galois(
        const Ciphertext<Scheme::BGV>& input1, Ciphertext<Scheme::BGV>& output,
        const Galoiskey<Scheme::BGV>& galois_key, int galois_elt,
        const ExecutionOptions& options)
    {
        validate_rotation_input(input1);
        galois_key.validate_context(context_);

        if (!has_galois_key(galois_key, galois_elt))
        {
            throw KeyNotFoundError(error_message(
                "Galois key not present for Galois element ", galois_elt,
                "! Generate the Galoiskey with this element."));
        }

        input_storage_manager(
            input1,
            [&](Ciphertext<Scheme::BGV>& input1_)
            {
                output_storage_manager(
                    output,
                    [&](Ciphertext<Scheme::BGV>& output_)
                    {
                        GaloisDecomposition decomposition =
                            decompose_for_galois(input1_, options.stream_,
                                                 false);
                        apply_galois_decomposed(input1_, decomposition, output_,
                                                galois_key, galois_elt,
                                                options.stream_);
                    },
                    options);
            },
            options, (&input1 == &output));
    }

    __host__ void HEOperator<Scheme::BGV>::rotate_rows(
        const Ciphertext<Scheme::BGV>& input1, Ciphertext<Scheme::BGV>& output,
        const Galoiskey<Scheme::BGV>& galois_key, int shift,
        const ExecutionOptions& options)
    {
        validate_rotation_input(input1);
        galois_key.validate_context(context_);

        // Rotating by a multiple of the row size gives the input.
        shift %= (context_->n >> 1);
        if (shift == 0)
        {
            if (&input1 != &output)
            {
                output = input1;
            }
            return;
        }

        std::vector<int> galois_elts;
        const int galois_elt =
            steps_to_galois_elt(shift, context_->n, galois_key.group_order_);
        if (has_galois_key(galois_key, galois_elt))
        {
            galois_elts.push_back(galois_elt);
        }
        else
        {
            // The power of two steps of shift.
            int shift_num = std::abs(shift);
            const int negative = (shift < 0) ? -1 : 1;
            while (shift_num != 0)
            {
                const int power_2 = 1 << int(log2(shift_num));
                shift_num -= power_2;
                const int step = power_2 * negative;
                if (galois_key.galois_elt.find(step) ==
                    galois_key.galois_elt.end())
                {
                    throw KeyNotFoundError(error_message(
                        "Galois key not present for rotation step ", step,
                        " (needed for shift ", shift,
                        ")! Generate the Galoiskey with this shift."));
                }
                galois_elts.push_back(galois_key.galois_elt.at(step));
            }
        }

        input_storage_manager(
            input1,
            [&](Ciphertext<Scheme::BGV>& input1_)
            {
                output_storage_manager(
                    output,
                    [&](Ciphertext<Scheme::BGV>& output_)
                    {
                        const Ciphertext<Scheme::BGV>* current = &input1_;
                        for (int element : galois_elts)
                        {
                            GaloisDecomposition decomposition =
                                decompose_for_galois(*current, options.stream_,
                                                     false);
                            apply_galois_decomposed(*current, decomposition,
                                                    output_, galois_key,
                                                    element, options.stream_);
                            current = &output_;
                        }
                    },
                    options);
            },
            options, (&input1 == &output));
    }

    __host__ void HEOperator<Scheme::BGV>::rotate_columns(
        const Ciphertext<Scheme::BGV>& input1, Ciphertext<Scheme::BGV>& output,
        const Galoiskey<Scheme::BGV>& galois_key,
        const ExecutionOptions& options)
    {
        apply_galois(input1, output, galois_key, galois_key.galois_elt_zero,
                     options);
    }

    __host__ std::vector<Ciphertext<Scheme::BGV>>
    HEOperator<Scheme::BGV>::rotate_rows_hoisted(
        const Ciphertext<Scheme::BGV>& input1,
        const Galoiskey<Scheme::BGV>& galois_key,
        const std::vector<int>& shifts, const ExecutionOptions& options)
    {
        validate_rotation_input(input1);
        galois_key.validate_context(context_);

        std::vector<Ciphertext<Scheme::BGV>> results;
        results.reserve(shifts.size());
        input_storage_manager(
            input1,
            [&](Ciphertext<Scheme::BGV>& input1_)
            {
                std::optional<GaloisDecomposition> decomposition;
                for (int shift : shifts)
                {
                    Ciphertext<Scheme::BGV> output(context_, options);
                    // Rotating by a multiple of the row size gives the input.
                    shift %= (context_->n >> 1);
                    const int galois_elt =
                        (shift == 0)
                            ? 0
                            : steps_to_galois_elt(shift, context_->n,
                                                  galois_key.group_order_);
                    if (shift == 0)
                    {
                        output = input1;
                    }
                    else if (has_galois_key(galois_key, galois_elt))
                    {
                        if (!decomposition)
                        {
                            decomposition =
                                decompose_for_galois(input1_, options.stream_);
                        }
                        output_storage_manager(
                            output,
                            [&](Ciphertext<Scheme::BGV>& output_)
                            {
                                apply_galois_decomposed(
                                    input1_, *decomposition, output_,
                                    galois_key, galois_elt, options.stream_);
                            },
                            options);
                    }
                    else
                    {
                        rotate_rows(input1_, output, galois_key, shift,
                                    options);
                    }
                    results.push_back(std::move(output));
                }
            },
            options, false);
        return results;
    }

    __host__ void
    HEOperator<Scheme::BGV>::keyswitch(const Ciphertext<Scheme::BGV>& input1,
                                       Ciphertext<Scheme::BGV>& output,
                                       const Switchkey<Scheme::BGV>& switch_key,
                                       const ExecutionOptions& options)
    {
        validate_rotation_input(input1);
        switch_key.validate_context(context_);

        input_storage_manager(
            input1,
            [&](Ciphertext<Scheme::BGV>& input1_)
            {
                output_storage_manager(
                    output,
                    [&](Ciphertext<Scheme::BGV>& output_)
                    {
                        const cudaStream_t stream = options.stream_;
                        const int depth = input1_.depth_;
                        const int count = context_->Q_size - depth;
                        const int rns_count = context_->Q_prime_size - depth;

                        GaloisDecomposition decomposition =
                            decompose_for_galois(input1_, stream, false);

                        std::optional<DeviceVector<Data64>> key_copy;
                        if (switch_key.storage_type_ != storage_type::device)
                        {
                            key_copy.emplace(switch_key.host_location_, stream);
                        }
                        DeviceVector<Data64> key_switched(
                            2 * context_->n * rns_count, stream);
                        multiply_accumulate_bgv(
                            decomposition.digits.data(), false,
                            key_copy ? key_copy->data() : switch_key.data(),
                            key_switched.data(), depth, stream);

                        DeviceVector<Data64> output_memory(
                            2 * context_->n * count, stream);
                        mod_down_bgv(key_switched.data(), input1_.data(),
                                     nullptr, output_memory.data(), depth, 1, 0,
                                     stream);

                        const Data64 correction_factor =
                            input1_.correction_factor_;

                        output_.scheme_ = context_->scheme_;
                        output_.context_id_ = context_->context_id_;
                        output_.ring_size_ = context_->n;
                        output_.coeff_modulus_count_ = context_->Q_size;
                        output_.cipher_size_ = 2;
                        output_.depth_ = depth;
                        output_.in_ntt_domain_ = true;
                        output_.correction_factor_ = correction_factor;
                        output_.relinearization_required_ = false;
                        output_.ciphertext_generated_ = true;

                        output_.memory_set(std::move(output_memory));
                    },
                    options);
            },
            options, (&input1 == &output));
    }

    __host__ void HEOperator<Scheme::BGV>::multiply_power_of_X(
        const Ciphertext<Scheme::BGV>& input1, Ciphertext<Scheme::BGV>& output,
        int index, const ExecutionOptions& options)
    {
        input1.validate_context(context_);

        const int n = context_->n;
        if (index < 0 || index >= 2 * n)
        {
            throw ParameterError(error_message(
                "Invalid index ", index, "! Expected 0 to ", 2 * n - 1, "."));
        }

        const int cipher_size = input1.relinearization_required_ ? 3 : 2;
        const int depth = input1.depth_;
        const int count = context_->Q_size - depth;

        // X^index as a plaintext polynomial: X^(index - N) = -X^index.
        std::vector<Data64> monomial(n, 0);
        monomial[index % n] =
            (index < n) ? 1 : context_->plain_modulus_.value - 1;

        input_storage_manager(
            input1,
            [&](Ciphertext<Scheme::BGV>& input1_)
            {
                output_storage_manager(
                    output,
                    [&](Ciphertext<Scheme::BGV>& output_)
                    {
                        const cudaStream_t stream = options.stream_;
                        DeviceVector<Data64> monomial_device(monomial, stream);
                        DeviceVector<Data64> lifted(n * count, stream);
                        plain_lift_ntt(monomial_device.data(), 1, lifted.data(),
                                       context_->ntt_table_->data(),
                                       context_->modulus_->data(),
                                       context_->plain_modulus_, count,
                                       context_->n_power, stream);

                        DeviceVector<Data64> output_memory(
                            cipher_size * n * count, stream);
                        cipherplain_kernel<<<dim3((n >> 8), count, cipher_size),
                                             256, 0, stream>>>(
                            input1_.data(), lifted.data(), output_memory.data(),
                            context_->modulus_->data(), context_->n_power,
                            count);
                        HEONGPU_CUDA_CHECK(cudaGetLastError());

                        const Data64 correction_factor =
                            input1_.correction_factor_;
                        const bool relinearization_required =
                            input1_.relinearization_required_;

                        output_.scheme_ = context_->scheme_;
                        output_.context_id_ = context_->context_id_;
                        output_.ring_size_ = context_->n;
                        output_.coeff_modulus_count_ = context_->Q_size;
                        output_.cipher_size_ = cipher_size;
                        output_.depth_ = depth;
                        output_.in_ntt_domain_ = true;
                        output_.correction_factor_ = correction_factor;
                        output_.relinearization_required_ =
                            relinearization_required;
                        output_.ciphertext_generated_ = true;

                        output_.memory_set(std::move(output_memory));
                    },
                    options);
            },
            options, (&input1 == &output));
    }

    HEArithmeticOperator<Scheme::BGV>::HEArithmeticOperator(
        HEContext<Scheme::BGV> context, HEEncoder<Scheme::BGV>& encoder)
        : HEOperator<Scheme::BGV>(context, encoder)
    {
    }

    HELogicOperator<Scheme::BGV>::HELogicOperator(
        HEContext<Scheme::BGV> context, HEEncoder<Scheme::BGV>& encoder)
        : HEOperator<Scheme::BGV>(context, encoder)
    {
        one_ = Plaintext<Scheme::BGV>(context_);
        encoder.encode(one_, std::vector<uint64_t>(context_->n, 1));
        transform_to_ntt_inplace(one_);
    }

    __host__ void
    HELogicOperator<Scheme::BGV>::NOT(const Ciphertext<Scheme::BGV>& input1,
                                      Ciphertext<Scheme::BGV>& output,
                                      const ExecutionOptions& options)
    {
        const ExecutionOptions inner =
            ExecutionOptions().set_stream(options.stream_);
        Ciphertext<Scheme::BGV> result =
            add_plain(negate(input1, inner), one_, inner);
        output = std::move(result);
        if (options.storage_ == storage_type::host)
        {
            output.store_in_host(options.stream_);
        }
    }

    __host__ void HELogicOperator<Scheme::BGV>::apply_gate(
        gate type, const Ciphertext<Scheme::BGV>& input1,
        const Ciphertext<Scheme::BGV>* input2,
        const Plaintext<Scheme::BGV>* plain, Ciphertext<Scheme::BGV>& output,
        const Relinkey<Scheme::BGV>* relin_key, const ExecutionOptions& options)
    {
        const ExecutionOptions inner =
            ExecutionOptions().set_stream(options.stream_);

        Ciphertext<Scheme::BGV> product =
            input2 ? multiply_relinearize(input1, *input2, *relin_key, inner)
                   : multiply_plain(input1, *plain, inner);

        Ciphertext<Scheme::BGV> result;
        if ((type == gate::and_gate) || (type == gate::nand_gate))
        {
            result = std::move(product);
        }
        else
        {
            Ciphertext<Scheme::BGV> sum =
                input2 ? add(input1, *input2, inner)
                       : add_plain(input1, *plain, inner);
            if ((type == gate::xor_gate) || (type == gate::xnor_gate))
            {
                product = add(product, product, inner);
            }
            result = sub(sum, product, inner);
        }

        if ((type == gate::nand_gate) || (type == gate::nor_gate) ||
            (type == gate::xnor_gate))
        {
            result = add_plain(negate(result, inner), one_, inner);
        }

        output = std::move(result);
        if (options.storage_ == storage_type::host)
        {
            output.store_in_host(options.stream_);
        }
    }

    __host__ void HELogicOperator<Scheme::BGV>::AND(
        const Ciphertext<Scheme::BGV>& input1,
        const Ciphertext<Scheme::BGV>& input2, Ciphertext<Scheme::BGV>& output,
        const Relinkey<Scheme::BGV>& relin_key, const ExecutionOptions& options)
    {
        apply_gate(gate::and_gate, input1, &input2, nullptr, output, &relin_key,
                   options);
    }

    __host__ void
    HELogicOperator<Scheme::BGV>::AND(const Ciphertext<Scheme::BGV>& input1,
                                      const Plaintext<Scheme::BGV>& input2,
                                      Ciphertext<Scheme::BGV>& output,
                                      const ExecutionOptions& options)
    {
        apply_gate(gate::and_gate, input1, nullptr, &input2, output, nullptr,
                   options);
    }

    __host__ void HELogicOperator<Scheme::BGV>::OR(
        const Ciphertext<Scheme::BGV>& input1,
        const Ciphertext<Scheme::BGV>& input2, Ciphertext<Scheme::BGV>& output,
        const Relinkey<Scheme::BGV>& relin_key, const ExecutionOptions& options)
    {
        apply_gate(gate::or_gate, input1, &input2, nullptr, output, &relin_key,
                   options);
    }

    __host__ void
    HELogicOperator<Scheme::BGV>::OR(const Ciphertext<Scheme::BGV>& input1,
                                     const Plaintext<Scheme::BGV>& input2,
                                     Ciphertext<Scheme::BGV>& output,
                                     const ExecutionOptions& options)
    {
        apply_gate(gate::or_gate, input1, nullptr, &input2, output, nullptr,
                   options);
    }

    __host__ void HELogicOperator<Scheme::BGV>::XOR(
        const Ciphertext<Scheme::BGV>& input1,
        const Ciphertext<Scheme::BGV>& input2, Ciphertext<Scheme::BGV>& output,
        const Relinkey<Scheme::BGV>& relin_key, const ExecutionOptions& options)
    {
        apply_gate(gate::xor_gate, input1, &input2, nullptr, output, &relin_key,
                   options);
    }

    __host__ void
    HELogicOperator<Scheme::BGV>::XOR(const Ciphertext<Scheme::BGV>& input1,
                                      const Plaintext<Scheme::BGV>& input2,
                                      Ciphertext<Scheme::BGV>& output,
                                      const ExecutionOptions& options)
    {
        apply_gate(gate::xor_gate, input1, nullptr, &input2, output, nullptr,
                   options);
    }

    __host__ void HELogicOperator<Scheme::BGV>::NAND(
        const Ciphertext<Scheme::BGV>& input1,
        const Ciphertext<Scheme::BGV>& input2, Ciphertext<Scheme::BGV>& output,
        const Relinkey<Scheme::BGV>& relin_key, const ExecutionOptions& options)
    {
        apply_gate(gate::nand_gate, input1, &input2, nullptr, output,
                   &relin_key, options);
    }

    __host__ void
    HELogicOperator<Scheme::BGV>::NAND(const Ciphertext<Scheme::BGV>& input1,
                                       const Plaintext<Scheme::BGV>& input2,
                                       Ciphertext<Scheme::BGV>& output,
                                       const ExecutionOptions& options)
    {
        apply_gate(gate::nand_gate, input1, nullptr, &input2, output, nullptr,
                   options);
    }

    __host__ void HELogicOperator<Scheme::BGV>::NOR(
        const Ciphertext<Scheme::BGV>& input1,
        const Ciphertext<Scheme::BGV>& input2, Ciphertext<Scheme::BGV>& output,
        const Relinkey<Scheme::BGV>& relin_key, const ExecutionOptions& options)
    {
        apply_gate(gate::nor_gate, input1, &input2, nullptr, output, &relin_key,
                   options);
    }

    __host__ void
    HELogicOperator<Scheme::BGV>::NOR(const Ciphertext<Scheme::BGV>& input1,
                                      const Plaintext<Scheme::BGV>& input2,
                                      Ciphertext<Scheme::BGV>& output,
                                      const ExecutionOptions& options)
    {
        apply_gate(gate::nor_gate, input1, nullptr, &input2, output, nullptr,
                   options);
    }

    __host__ void HELogicOperator<Scheme::BGV>::XNOR(
        const Ciphertext<Scheme::BGV>& input1,
        const Ciphertext<Scheme::BGV>& input2, Ciphertext<Scheme::BGV>& output,
        const Relinkey<Scheme::BGV>& relin_key, const ExecutionOptions& options)
    {
        apply_gate(gate::xnor_gate, input1, &input2, nullptr, output,
                   &relin_key, options);
    }

    __host__ void
    HELogicOperator<Scheme::BGV>::XNOR(const Ciphertext<Scheme::BGV>& input1,
                                       const Plaintext<Scheme::BGV>& input2,
                                       Ciphertext<Scheme::BGV>& output,
                                       const ExecutionOptions& options)
    {
        apply_gate(gate::xnor_gate, input1, nullptr, &input2, output, nullptr,
                   options);
    }

} // namespace heongpu
