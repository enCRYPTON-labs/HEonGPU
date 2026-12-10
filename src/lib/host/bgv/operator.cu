// Copyright 2024-2026 Alişah Özcan
// Copyright 2026 enCRYPTON-Labs
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#include <heongpu/host/bgv/operator.cuh>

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

    HEArithmeticOperator<Scheme::BGV>::HEArithmeticOperator(
        HEContext<Scheme::BGV> context, HEEncoder<Scheme::BGV>& encoder)
        : HEOperator<Scheme::BGV>(context, encoder)
    {
    }

} // namespace heongpu
