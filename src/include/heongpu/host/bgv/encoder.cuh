// Copyright 2024-2026 Alişah Özcan
// Copyright 2026 enCRYPTON-Labs
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#ifndef HEONGPU_BGV_ENCODER_H
#define HEONGPU_BGV_ENCODER_H

#include "gpuntt/ntt_merge/ntt.cuh"
#include "gpufft/fft.cuh"
#include <heongpu/kernel/encoding.cuh>
#include <heongpu/host/bgv/context.cuh>
#include <heongpu/host/bgv/plaintext.cuh>

namespace heongpu
{

    /**
     * @brief HEEncoder is responsible for encoding messages into plaintexts
     * suitable for homomorphic encryption.
     *
     * For BGV it puts vectors of integers modulo the plaintext modulus t into
     * the N slots of a plaintext (batching) and takes them out of it.
     */
    template <> class HEEncoder<Scheme::BGV>
    {
        template <Scheme S> friend class HEOperator;
        template <Scheme S> friend class HEArithmeticOperator;
        template <Scheme S> friend class HELogicOperator;

      public:
        /**
         * @brief Constructs a new HEEncoder object with specified parameters.
         *
         * @param context Reference to the Parameters object that sets the
         * encode parameters.
         */
        __host__ HEEncoder(HEContext<Scheme::BGV> context);

        /**
         * @brief Encodes a message into a plaintext.
         *
         * @param plain Plaintext object where the result of the encoding will
         * be stored.
         * @param message Vector of unsigned 64-bit integers representing the
         * message to be encoded.
         */
        __host__ void
        encode(Plaintext<Scheme::BGV>& plain,
               const std::vector<uint64_t>& message,
               const ExecutionOptions& options = ExecutionOptions())
        {
            if (message.size() > slot_count())
                throw std::invalid_argument(
                    "Vector size can not be higher than slot count!");

            output_storage_manager(
                plain,
                [&](Plaintext<Scheme::BGV>& plain_)
                {
                    encode_bgv(plain_, message, options.stream_);

                    plain_.plain_size_ = context_->n;
                    plain_.scheme_ = context_->scheme_;
                    plain_.context_id_ = context_->context_id_;
                    plain_.in_ntt_domain_ = false;
                    plain_.plaintext_generated_ = true;
                },
                options);
        }

        /**
         * @brief Encodes a message of signed 64-bit integers into a plaintext.
         *
         * @param plain Plaintext object where the result of the encoding will
         * be stored.
         * @param message Vector of signed 64-bit integers representing the
         * message to be encoded.
         */
        __host__ void
        encode(Plaintext<Scheme::BGV>& plain,
               const std::vector<int64_t>& message,
               const ExecutionOptions& options = ExecutionOptions())
        {
            if (message.size() > slot_count())
                throw std::invalid_argument(
                    "Vector size can not be higher than slot count!");

            output_storage_manager(
                plain,
                [&](Plaintext<Scheme::BGV>& plain_)
                {
                    encode_bgv(plain_, message, options.stream_);

                    plain_.plain_size_ = context_->n;
                    plain_.scheme_ = context_->scheme_;
                    plain_.context_id_ = context_->context_id_;
                    plain_.in_ntt_domain_ = false;
                    plain_.plaintext_generated_ = true;
                },
                options);
        }

        /**
         * @brief Encodes a message into a plaintext.
         *
         * @param plain Plaintext object where the result of the encoding will
         * be stored.
         * @param message HostVector of unsigned 64-bit integers representing
         * the message to be encoded.
         */
        __host__ void
        encode(Plaintext<Scheme::BGV>& plain,
               const HostVector<uint64_t>& message,
               const ExecutionOptions& options = ExecutionOptions())
        {
            if (message.size() > slot_count())
                throw std::invalid_argument(
                    "Vector size can not be higher than slot count!");

            output_storage_manager(
                plain,
                [&](Plaintext<Scheme::BGV>& plain_)
                {
                    encode_bgv(plain_, message, options.stream_);

                    plain_.plain_size_ = context_->n;
                    plain_.scheme_ = context_->scheme_;
                    plain_.context_id_ = context_->context_id_;
                    plain_.in_ntt_domain_ = false;
                    plain_.plaintext_generated_ = true;
                },
                options);
        }

        /**
         * @brief Encodes a message of signed 64-bit integers into a plaintext.
         *
         * @param plain Plaintext object where the result of the encoding will
         * be stored.
         * @param message HostVector of signed 64-bit integers representing the
         * message to be encoded.
         */
        __host__ void
        encode(Plaintext<Scheme::BGV>& plain,
               const HostVector<int64_t>& message,
               const ExecutionOptions& options = ExecutionOptions())
        {
            if (message.size() > slot_count())
                throw std::invalid_argument(
                    "Vector size can not be higher than slot count!");

            output_storage_manager(
                plain,
                [&](Plaintext<Scheme::BGV>& plain_)
                {
                    encode_bgv(plain_, message, options.stream_);

                    plain_.plain_size_ = context_->n;
                    plain_.scheme_ = context_->scheme_;
                    plain_.context_id_ = context_->context_id_;
                    plain_.in_ntt_domain_ = false;
                    plain_.plaintext_generated_ = true;
                },
                options);
        }

        /**
         * @brief Decodes a plaintext into a vector of unsigned 64-bit integers.
         *
         * @param message Vector where the decoded message will be stored.
         * @param plain Plaintext object to be decoded.
         */
        __host__ void
        decode(std::vector<uint64_t>& message,
               const Plaintext<Scheme::BGV>& plain,
               const ExecutionOptions& options = ExecutionOptions())
        {
            plain.validate_context(context_);

            input_storage_manager(
                plain,
                [&](Plaintext<Scheme::BGV>& plain_)
                { decode_bgv(message, plain_, options.stream_); },
                options, false);
        }

        /**
         * @brief Decodes a plaintext into a vector of signed 64-bit integers.
         *
         * @param message Vector where the decoded message will be stored.
         * @param plain Plaintext object to be decoded.
         */
        __host__ void
        decode(std::vector<int64_t>& message,
               const Plaintext<Scheme::BGV>& plain,
               const ExecutionOptions& options = ExecutionOptions())
        {
            plain.validate_context(context_);

            input_storage_manager(
                plain,
                [&](Plaintext<Scheme::BGV>& plain_)
                { decode_bgv(message, plain_, options.stream_); },
                options, false);
        }

        //

        /**
         * @brief Decodes a plaintext into a HostVector of unsigned 64-bit
         * integers.
         *
         * @param message HostVector where the decoded message will be stored.
         * @param plain Plaintext object to be decoded.
         */
        __host__ void
        decode(HostVector<uint64_t>& message,
               const Plaintext<Scheme::BGV>& plain,
               const ExecutionOptions& options = ExecutionOptions())
        {
            plain.validate_context(context_);

            input_storage_manager(
                plain,
                [&](Plaintext<Scheme::BGV>& plain_)
                { decode_bgv(message, plain_, options.stream_); },
                options, false);
        }

        /**
         * @brief Decodes a plaintext into a HostVector of signed 64-bit
         * integers.
         *
         * @param message HostVector where the decoded message will be stored.
         * @param plain Plaintext object to be decoded.
         */
        __host__ void
        decode(HostVector<int64_t>& message,
               const Plaintext<Scheme::BGV>& plain,
               const ExecutionOptions& options = ExecutionOptions())
        {
            plain.validate_context(context_);

            input_storage_manager(
                plain,
                [&](Plaintext<Scheme::BGV>& plain_)
                { decode_bgv(message, plain_, options.stream_); },
                options, false);
        }

        /**
         * @brief Returns the number of slots.
         *
         * @return int Number of slots.
         */
        inline int slot_count() const noexcept
        {
            return context_ ? context_->n : 0;
        }

        HEEncoder() = default;
        HEEncoder(const HEEncoder& copy) = default;
        HEEncoder(HEEncoder&& source) = default;
        HEEncoder& operator=(const HEEncoder& assign) = default;
        HEEncoder& operator=(HEEncoder&& assign) = default;

        // Value-returning versions of the functions above. They give the
        // same results.

        /**
         * @brief Returns message encoded into a new plaintext; see
         * encode(plain, message).
         */
        __host__ Plaintext<Scheme::BGV>
        encode(const std::vector<uint64_t>& message,
               const ExecutionOptions& options = ExecutionOptions())
        {
            Plaintext<Scheme::BGV> output(context_, options);
            encode(output, message, options);
            return output;
        }

        /**
         * @brief Returns message encoded into a new plaintext; see
         * encode(plain, message).
         */
        __host__ Plaintext<Scheme::BGV>
        encode(const std::vector<int64_t>& message,
               const ExecutionOptions& options = ExecutionOptions())
        {
            Plaintext<Scheme::BGV> output(context_, options);
            encode(output, message, options);
            return output;
        }

        /**
         * @brief Returns the values decoded from plain; see decode(message,
         * plain).
         */
        __host__ std::vector<uint64_t>
        decode(const Plaintext<Scheme::BGV>& plain,
               const ExecutionOptions& options = ExecutionOptions())
        {
            std::vector<uint64_t> message;
            decode(message, plain, options);
            return message;
        }

      private:
        __host__ void encode_bgv(Plaintext<Scheme::BGV>& plain,
                                 const std::vector<uint64_t>& message,
                                 const cudaStream_t stream);

        __host__ void encode_bgv(Plaintext<Scheme::BGV>& plain,
                                 const std::vector<int64_t>& message,
                                 const cudaStream_t stream);

        __host__ void encode_bgv(Plaintext<Scheme::BGV>& plain,
                                 const HostVector<uint64_t>& message,
                                 const cudaStream_t stream);

        __host__ void encode_bgv(Plaintext<Scheme::BGV>& plain,
                                 const HostVector<int64_t>& message,
                                 const cudaStream_t stream);

        __host__ void decode_bgv(std::vector<uint64_t>& message,
                                 Plaintext<Scheme::BGV>& plain,
                                 const cudaStream_t stream);

        __host__ void decode_bgv(std::vector<int64_t>& message,
                                 Plaintext<Scheme::BGV>& plain,
                                 const cudaStream_t stream);

        __host__ void decode_bgv(HostVector<uint64_t>& message,
                                 Plaintext<Scheme::BGV>& plain,
                                 const cudaStream_t stream);

        __host__ void decode_bgv(HostVector<int64_t>& message,
                                 Plaintext<Scheme::BGV>& plain,
                                 const cudaStream_t stream);

      private:
        HEContext<Scheme::BGV> context_;
        std::shared_ptr<DeviceVector<Data64>> encoding_location_;
    };

} // namespace heongpu
#endif // HEONGPU_BGV_ENCODER_H
