// Copyright 2024-2026 Alişah Özcan
// Copyright 2026 enCRYPTON-Labs
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#include <heongpu/host/bgv/mpcmanager.cuh>
#include <heongpu/kernel/encoding.cuh>

namespace heongpu
{
    __host__ HEMultiPartyManager<Scheme::BGV>::HEMultiPartyManager(
        HEContext<Scheme::BGV> context)
    {
        if (!context || !context->context_generated_)
        {
            throw StateError(
                "HEContext is not generated! Create the "
                "context with GenHEContext and call generate() before "
                "using it.");
        }

        context_ = std::move(context);
        new_seed_ = RNGSeed();
    }

    __host__ void HEMultiPartyManager<Scheme::BGV>::generate_public_key_stage1(
        MultipartyPublickey<Scheme::BGV>& pk, Secretkey<Scheme::BGV>& sk,
        const cudaStream_t stream)
    {
        DeviceVector<Data64> output_memory(
            (2 * context_->Q_prime_size * context_->n), stream);

        RNGSeed common_seed = pk.seed();

        DeviceVector<Data64> errors_a(2 * context_->Q_prime_size * context_->n,
                                      stream);
        Data64* error_poly = errors_a.data();
        Data64* a_poly = error_poly + (context_->Q_prime_size * context_->n);

        RandomNumberGenerator::instance().with_seed(
            common_seed, stream,
            [&]
            {
                RandomNumberGenerator::instance()
                    .modular_ternary_random_number_generation(
                        a_poly, context_->modulus_->data(), context_->n_power,
                        context_->Q_prime_size, 1, stream);
            });

        RandomNumberGenerator::instance()
            .modular_gaussian_random_number_generation(
                error_std_dev, error_poly, context_->modulus_->data(),
                context_->n_power, context_->Q_prime_size, 1, stream);

        // The errors of BGV are multiples of t.
        error_plain_modulus_kernel<<<dim3((context_->n >> 8),
                                          context_->Q_prime_size, 1),
                                     256, 0, stream>>>(
            error_poly, context_->modulus_->data(),
            context_->plain_modulus_.value, context_->n_power,
            context_->Q_prime_size);
        HEONGPU_CUDA_CHECK(cudaGetLastError());

        gpuntt::ntt_rns_configuration<Data64> cfg_ntt = {
            .n_power = context_->n_power,
            .ntt_type = gpuntt::FORWARD,
            .ntt_layout = gpuntt::PerPolynomial,
            .reduction_poly = gpuntt::ReductionPolynomial::X_N_plus,
            .stream = stream};

        gpuntt::GPU_NTT_Inplace(errors_a.data(), context_->ntt_table_->data(),
                                context_->modulus_->data(), cfg_ntt,
                                context_->Q_prime_size, context_->Q_prime_size);
        HEONGPU_CUDA_CHECK(cudaGetLastError());

        publickey_gen_kernel<<<dim3((context_->n >> 8), context_->Q_prime_size,
                                    1),
                               256, 0, stream>>>(
            output_memory.data(), sk.data(), error_poly, a_poly,
            context_->modulus_->data(), context_->n_power,
            context_->Q_prime_size);
        HEONGPU_CUDA_CHECK(cudaGetLastError());

        pk.memory_set(std::move(output_memory));
    }

    __host__ void HEMultiPartyManager<Scheme::BGV>::generate_public_key_stage2(
        std::vector<MultipartyPublickey<Scheme::BGV>>& all_pk,
        Publickey<Scheme::BGV>& pk, const cudaStream_t stream)
    {
        int participant_count = all_pk.size();

        DeviceVector<Data64> output_memory(
            (2 * context_->Q_prime_size * context_->n), stream);

        global_memory_replace_kernel<<<dim3((context_->n >> 8),
                                            context_->Q_prime_size, 2),
                                       256, 0, stream>>>(
            all_pk[0].data(), output_memory.data(), context_->n_power);
        HEONGPU_CUDA_CHECK(cudaGetLastError());

        for (int i = 1; i < participant_count; i++)
        {
            threshold_pk_addition<<<dim3((context_->n >> 8),
                                         context_->Q_prime_size, 1),
                                    256, 0, stream>>>(
                all_pk[i].data(), output_memory.data(), output_memory.data(),
                context_->modulus_->data(), context_->n_power, false);
            HEONGPU_CUDA_CHECK(cudaGetLastError());
        }

        pk.memory_set(std::move(output_memory));
    }

    __host__ void
    HEMultiPartyManager<Scheme::BGV>::generate_bgv_relin_key_stage_1(
        MultipartyRelinkey<Scheme::BGV>& rk, Secretkey<Scheme::BGV>& sk,
        const ExecutionOptions& options)
    {
        sk.validate_context(context_);
        if (!sk.secret_key_generated_)
        {
            throw StateError("Secretkey is not generated! Call "
                             "HEKeyGenerator::generate_secret_key first.");
        }

        if (rk.relin_key_generated_)
        {
            throw StateError("Relinkey is already generated! "
                             "Use a new Relinkey object.");
        }

        input_storage_manager(
            sk,
            [&](Secretkey<Scheme::BGV>& sk_)
            {
                output_storage_manager(
                    rk,
                    [&](MultipartyRelinkey<Scheme::BGV>& rk_)
                    {
                        RNGSeed common_seed = rk.seed();

                        DeviceVector<Data64> random_values(
                            context_->Q_prime_size *
                                ((3 * context_->d_leveled->operator[](0)) + 1) *
                                context_->n,
                            options.stream_);
                        Data64* e0 = random_values.data();
                        Data64* e1 = e0 + (context_->Q_prime_size *
                                           context_->d_leveled->operator[](0) *
                                           context_->n);
                        Data64* u = e1 + (context_->Q_prime_size *
                                          context_->d_leveled->operator[](0) *
                                          context_->n);
                        Data64* common_a =
                            u + (context_->Q_prime_size * context_->n);

                        RandomNumberGenerator::instance().with_seed(
                            common_seed, options.stream_,
                            [&]
                            {
                                RandomNumberGenerator::instance()
                                    .modular_ternary_random_number_generation(
                                        common_a, context_->modulus_->data(),
                                        context_->n_power,
                                        context_->Q_prime_size,
                                        context_->d_leveled->operator[](0),
                                        options.stream_);
                            });

                        RandomNumberGenerator::instance()
                            .modular_gaussian_random_number_generation(
                                error_std_dev, e0, context_->modulus_->data(),
                                context_->n_power, context_->Q_prime_size,
                                2 * context_->d_leveled->operator[](0),
                                options.stream_);

                        // The errors of BGV are multiples of t.
                        error_plain_modulus_kernel<<<
                            dim3((context_->n >> 8), context_->Q_prime_size,
                                 2 * context_->d_leveled->operator[](0)),
                            256, 0, options.stream_>>>(
                            e0, context_->modulus_->data(),
                            context_->plain_modulus_.value, context_->n_power,
                            context_->Q_prime_size);
                        HEONGPU_CUDA_CHECK(cudaGetLastError());

                        RandomNumberGenerator::instance().with_seed(
                            new_seed_, options.stream_,
                            [&]
                            {
                                RandomNumberGenerator::instance()
                                    .modular_ternary_random_number_generation(
                                        u, context_->modulus_->data(),
                                        context_->n_power,
                                        context_->Q_prime_size, 1,
                                        options.stream_);
                            });

                        gpuntt::ntt_rns_configuration<Data64> cfg_ntt = {
                            .n_power = context_->n_power,
                            .ntt_type = gpuntt::FORWARD,
                            .ntt_layout = gpuntt::PerPolynomial,
                            .reduction_poly =
                                gpuntt::ReductionPolynomial::X_N_plus,
                            .stream = options.stream_};

                        gpuntt::GPU_NTT_Inplace(
                            random_values.data(), context_->ntt_table_->data(),
                            context_->modulus_->data(), cfg_ntt,
                            context_->Q_prime_size *
                                ((2 * context_->d_leveled->operator[](0)) + 1),
                            context_->Q_prime_size);
                        HEONGPU_CUDA_CHECK(cudaGetLastError());

                        DeviceVector<Data64> output_memory(rk_.relinkey_size_,
                                                           options.stream_);

                        multi_party_relinkey_piece_stage_I_kernel<<<
                            dim3((context_->n >> 8), context_->Q_prime_size, 1),
                            256, 0, options.stream_>>>(
                            output_memory.data(), sk.data(), common_a, u, e0,
                            e1, context_->modulus_->data(),
                            context_->factor_->data(),
                            context_->Sk_pair_leveled->operator[](0).data(),
                            context_->n_power, context_->Q_prime_size,
                            context_->d_leveled->operator[](0),
                            context_->Q_size, context_->P_size);
                        HEONGPU_CUDA_CHECK(cudaGetLastError());

                        rk_.memory_set(std::move(output_memory));

                        rk_.relin_key_generated_ = true;
                    },
                    options);
            },
            options, false);
    }

    __host__ void
    HEMultiPartyManager<Scheme::BGV>::generate_bgv_relin_key_stage_3(
        MultipartyRelinkey<Scheme::BGV>& rk_stage_1,
        MultipartyRelinkey<Scheme::BGV>& rk_stage_2, Secretkey<Scheme::BGV>& sk,
        const ExecutionOptions& options)
    {
        sk.validate_context(context_);
        if (!sk.secret_key_generated_)
        {
            throw StateError("Secretkey is not generated! Call "
                             "HEKeyGenerator::generate_secret_key first.");
        }

        if (!rk_stage_1.relin_key_generated_)
        {
            throw StateError("Relinkey1 is not generated! "
                             "Generate the stage 1 relinearization key first.");
        }

        if (rk_stage_2.relin_key_generated_)
        {
            throw StateError("Relinkey2 is already generated! "
                             "Use a new Relinkey object.");
        }

        input_storage_manager(
            sk,
            [&](Secretkey<Scheme::BGV>& sk_)
            {
                input_storage_manager(
                    rk_stage_1,
                    [&](MultipartyRelinkey<Scheme::BGV>& rk_stage_1_)
                    {
                        output_storage_manager(
                            rk_stage_2,
                            [&](MultipartyRelinkey<Scheme::BGV>& rk_stage_2_)
                            {
                                DeviceVector<Data64> random_values(
                                    context_->Q_prime_size *
                                        ((2 *
                                          context_->d_leveled->operator[](0)) +
                                         1) *
                                        context_->n,
                                    options.stream_);
                                Data64* e0 = random_values.data();
                                Data64* e1 =
                                    e0 + (context_->Q_prime_size *
                                          context_->d_leveled->operator[](0) *
                                          context_->n);
                                Data64* u =
                                    e1 + (context_->Q_prime_size *
                                          context_->d_leveled->operator[](0) *
                                          context_->n);

                                RandomNumberGenerator::instance()
                                    .modular_gaussian_random_number_generation(
                                        error_std_dev, e0,
                                        context_->modulus_->data(),
                                        context_->n_power,
                                        context_->Q_prime_size,
                                        2 * context_->d_leveled->operator[](0),
                                        options.stream_);

                                // The errors of BGV are multiples of t.
                                error_plain_modulus_kernel<<<
                                    dim3(
                                        (context_->n >> 8),
                                        context_->Q_prime_size,
                                        2 * context_->d_leveled->operator[](0)),
                                    256, 0, options.stream_>>>(
                                    e0, context_->modulus_->data(),
                                    context_->plain_modulus_.value,
                                    context_->n_power, context_->Q_prime_size);
                                HEONGPU_CUDA_CHECK(cudaGetLastError());

                                RandomNumberGenerator::instance().with_seed(
                                    new_seed_, options.stream_,
                                    [&]
                                    {
                                        RandomNumberGenerator::instance()
                                            .modular_ternary_random_number_generation(
                                                u, context_->modulus_->data(),
                                                context_->n_power,
                                                context_->Q_prime_size, 1,
                                                options.stream_);
                                    });

                                gpuntt::ntt_rns_configuration<Data64> cfg_ntt =
                                    {.n_power = context_->n_power,
                                     .ntt_type = gpuntt::FORWARD,
                                     .ntt_layout = gpuntt::PerPolynomial,
                                     .reduction_poly =
                                         gpuntt::ReductionPolynomial::X_N_plus,
                                     .stream = options.stream_};

                                gpuntt::GPU_NTT_Inplace(
                                    random_values.data(),
                                    context_->ntt_table_->data(),
                                    context_->modulus_->data(), cfg_ntt,
                                    context_->Q_prime_size *
                                        ((2 *
                                          context_->d_leveled->operator[](0)) +
                                         1),
                                    context_->Q_prime_size);
                                HEONGPU_CUDA_CHECK(cudaGetLastError());

                                DeviceVector<Data64> output_memory(
                                    rk_stage_2.relinkey_size_, options.stream_);

                                multi_party_relinkey_piece_stage_II_kernel<<<
                                    dim3((context_->n >> 8),
                                         context_->Q_prime_size, 1),
                                    256, 0, options.stream_>>>(
                                    rk_stage_1.data(), output_memory.data(),
                                    sk.data(), u, e0, e1,
                                    context_->modulus_->data(),
                                    context_->n_power, context_->Q_prime_size,
                                    context_->d_leveled->operator[](0));
                                HEONGPU_CUDA_CHECK(cudaGetLastError());

                                rk_stage_2.memory_set(std::move(output_memory));

                                rk_stage_2.relin_key_generated_ = true;
                            },
                            options);
                    },
                    options, false);
            },
            options, false);
    }

    __host__ void HEMultiPartyManager<Scheme::BGV>::generate_relin_key_stage_2(
        std::vector<MultipartyRelinkey<Scheme::BGV>>& all_rk,
        MultipartyRelinkey<Scheme::BGV>& rk, const ExecutionOptions& options)
    {
        int participant_count = all_rk.size();

        if (participant_count == 0)
        {
            throw std::invalid_argument(
                "No participant to generate common publickey!");
        }

        for (int i = 0; i < participant_count; i++)
        {
            if (!all_rk[i].relin_key_generated_)
            {
                throw std::invalid_argument(
                    "MultipartyRelinkey is not generated!");
            }
        }

        int dimension;
        dimension = rk.d_;

        input_vector_storage_manager(
            all_rk,
            [&](std::vector<MultipartyRelinkey<Scheme::BGV>>& all_rk_)
            {
                output_storage_manager(
                    rk,
                    [&](MultipartyRelinkey<Scheme::BGV>& rk_)
                    {
                        DeviceVector<Data64> output_memory(rk_.relinkey_size_,
                                                           options.stream_);

                        multi_party_relinkey_stage_I_kernel<<<
                            dim3((context_->n >> 8), context_->Q_prime_size, 1),
                            256, 0, options.stream_>>>(
                            all_rk[0].data(), output_memory.data(),
                            context_->modulus_->data(), context_->n_power,
                            context_->Q_prime_size, dimension, true);
                        HEONGPU_CUDA_CHECK(cudaGetLastError());

                        for (int i = 1; i < participant_count; i++)
                        {
                            multi_party_relinkey_stage_I_kernel<<<
                                dim3((context_->n >> 8), context_->Q_prime_size,
                                     1),
                                256, 0, options.stream_>>>(
                                all_rk[i].data(), output_memory.data(),
                                context_->modulus_->data(), context_->n_power,
                                context_->Q_prime_size, dimension, false);
                            HEONGPU_CUDA_CHECK(cudaGetLastError());
                        }

                        rk_.memory_set(std::move(output_memory));

                        rk_.relin_key_generated_ = true;
                    },
                    options);
            },
            options, false);
    }

    __host__ void HEMultiPartyManager<Scheme::BGV>::generate_relin_key_stage_4(
        std::vector<MultipartyRelinkey<Scheme::BGV>>& all_rk,
        MultipartyRelinkey<Scheme::BGV>& rk_common_stage1,
        Relinkey<Scheme::BGV>& rk, const ExecutionOptions& options)
    {
        int participant_count = all_rk.size();

        if (participant_count == 0)
        {
            throw std::invalid_argument(
                "No participant to generate common publickey!");
        }

        for (int i = 0; i < participant_count; i++)
        {
            if (!all_rk[i].relin_key_generated_)
            {
                throw std::invalid_argument(
                    "MultipartyRelinkey is not generated!");
            }
        }

        if (!rk_common_stage1.relin_key_generated_)
        {
            throw std::logic_error("Common Relinkey is not generated!");
        }

        int dimension;
        dimension = rk.d_;

        input_vector_storage_manager(
            all_rk,
            [&](std::vector<MultipartyRelinkey<Scheme::BGV>>& all_rk_)
            {
                input_storage_manager(
                    rk_common_stage1,
                    [&](MultipartyRelinkey<Scheme::BGV>& rk_common_stage1_)
                    {
                        output_storage_manager(
                            rk,
                            [&](Relinkey<Scheme::BGV>& rk_)
                            {
                                DeviceVector<Data64> output_memory(
                                    rk_.relinkey_size_, options.stream_);

                                multi_party_relinkey_stage_II_kernel<<<
                                    dim3((context_->n >> 8),
                                         context_->Q_prime_size, 1),
                                    256, 0, options.stream_>>>(
                                    all_rk[0].data(), rk_common_stage1.data(),
                                    output_memory.data(),
                                    context_->modulus_->data(),
                                    context_->n_power, context_->Q_prime_size,
                                    dimension);
                                HEONGPU_CUDA_CHECK(cudaGetLastError());

                                for (int i = 1; i < participant_count; i++)
                                {
                                    multi_party_relinkey_stage_II_kernel<<<
                                        dim3((context_->n >> 8),
                                             context_->Q_prime_size, 1),
                                        256, 0, options.stream_>>>(
                                        all_rk[i].data(), output_memory.data(),
                                        context_->modulus_->data(),
                                        context_->n_power,
                                        context_->Q_prime_size, dimension);
                                    HEONGPU_CUDA_CHECK(cudaGetLastError());
                                }

                                rk_.memory_set(std::move(output_memory));

                                rk_.relin_key_generated_ = true;
                            },
                            options);
                    },
                    options, false);
            },
            options, false);
    }

    __host__ void HEMultiPartyManager<Scheme::BGV>::generate_galois_key_stage_1(
        MultipartyGaloiskey<Scheme::BGV>& gk, Secretkey<Scheme::BGV>& sk,
        const ExecutionOptions& options)
    {
        sk.validate_context(context_);
        if (!sk.secret_key_generated_)
        {
            throw StateError("Secretkey is not generated! Call "
                             "HEKeyGenerator::generate_secret_key first.");
        }

        if (gk.galois_key_generated_)
        {
            throw StateError("Galoiskey is already generated! "
                             "Use a new Galoiskey object.");
        }

        RNGSeed common_seed = gk.seed();

        DeviceVector<Data64> errors_a(2 * context_->Q_prime_size *
                                          context_->d_leveled->operator[](0) *
                                          context_->n,
                                      options.stream_);
        Data64* error_poly = errors_a.data();
        Data64* a_poly =
            error_poly + (context_->Q_prime_size *
                          context_->d_leveled->operator[](0) * context_->n);

        RandomNumberGenerator::instance().with_seed(
            common_seed, options.stream_,
            [&]
            {
                RandomNumberGenerator::instance()
                    .modular_ternary_random_number_generation(
                        a_poly, context_->modulus_->data(), context_->n_power,
                        context_->Q_prime_size,
                        context_->d_leveled->operator[](0), options.stream_);
            });

        input_storage_manager(
            sk,
            [&](Secretkey<Scheme::BGV>& sk_)
            {
                if (!gk.customized)
                {
                    // Positive Row Shift
                    for (auto& galois : gk.galois_elt)
                    {
                        RandomNumberGenerator::instance()
                            .modular_gaussian_random_number_generation(
                                error_std_dev, error_poly,
                                context_->modulus_->data(), context_->n_power,
                                context_->Q_prime_size,
                                context_->d_leveled->operator[](0),
                                options.stream_);

                        // The errors of BGV are multiples of t.
                        error_plain_modulus_kernel<<<
                            dim3((context_->n >> 8), context_->Q_prime_size,
                                 context_->d_leveled->operator[](0)),
                            256, 0, options.stream_>>>(
                            error_poly, context_->modulus_->data(),
                            context_->plain_modulus_.value, context_->n_power,
                            context_->Q_prime_size);
                        HEONGPU_CUDA_CHECK(cudaGetLastError());

                        gpuntt::ntt_rns_configuration<Data64> cfg_ntt = {
                            .n_power = context_->n_power,
                            .ntt_type = gpuntt::FORWARD,
                            .ntt_layout = gpuntt::PerPolynomial,
                            .reduction_poly =
                                gpuntt::ReductionPolynomial::X_N_plus,
                            .stream = options.stream_};

                        gpuntt::GPU_NTT_Inplace(
                            error_poly, context_->ntt_table_->data(),
                            context_->modulus_->data(), cfg_ntt,
                            context_->d_leveled->operator[](0) *
                                context_->Q_prime_size,
                            context_->Q_prime_size);
                        HEONGPU_CUDA_CHECK(cudaGetLastError());

                        int inv_galois =
                            modInverse(galois.second, 2 * context_->n);

                        DeviceVector<Data64> output_memory(gk.galoiskey_size_,
                                                           options.stream_);

                        galoiskey_gen_II_kernel<<<
                            dim3((context_->n >> 8), context_->Q_prime_size, 1),
                            256, 0, options.stream_>>>(
                            output_memory.data(), sk.data(), error_poly, a_poly,
                            context_->modulus_->data(),
                            context_->factor_->data(), inv_galois,
                            context_->Sk_pair_leveled->operator[](0).data(),
                            context_->n_power, context_->Q_prime_size,
                            context_->d_leveled->operator[](0),
                            context_->Q_size, context_->P_size);
                        HEONGPU_CUDA_CHECK(cudaGetLastError());

                        if (detail::stored_type(options.storage_) ==
                            storage_type::device)
                        {
                            gk.device_location_[galois.second] =
                                std::move(output_memory);
                        }
                        else
                        {
                            gk.host_location_[galois.second] =
                                HostVector<Data64>(gk.galoiskey_size_);
                            cudaMemcpyAsync(
                                gk.host_location_[galois.second].data(),
                                output_memory.data(),
                                gk.galoiskey_size_ * sizeof(Data64),
                                cudaMemcpyDeviceToHost, options.stream_);
                            HEONGPU_CUDA_CHECK(cudaGetLastError());
                        }
                    }

                    // Columns Rotate
                    RandomNumberGenerator::instance()
                        .modular_gaussian_random_number_generation(
                            error_std_dev, error_poly,
                            context_->modulus_->data(), context_->n_power,
                            context_->Q_prime_size,
                            context_->d_leveled->operator[](0),
                            options.stream_);

                    // The errors of BGV are multiples of t.
                    error_plain_modulus_kernel<<<
                        dim3((context_->n >> 8), context_->Q_prime_size,
                             context_->d_leveled->operator[](0)),
                        256, 0, options.stream_>>>(
                        error_poly, context_->modulus_->data(),
                        context_->plain_modulus_.value, context_->n_power,
                        context_->Q_prime_size);
                    HEONGPU_CUDA_CHECK(cudaGetLastError());

                    gpuntt::ntt_rns_configuration<Data64> cfg_ntt = {
                        .n_power = context_->n_power,
                        .ntt_type = gpuntt::FORWARD,
                        .ntt_layout = gpuntt::PerPolynomial,
                        .reduction_poly = gpuntt::ReductionPolynomial::X_N_plus,
                        .stream = options.stream_};

                    gpuntt::GPU_NTT_Inplace(error_poly,
                                            context_->ntt_table_->data(),
                                            context_->modulus_->data(), cfg_ntt,
                                            context_->d_leveled->operator[](0) *
                                                context_->Q_prime_size,
                                            context_->Q_prime_size);
                    HEONGPU_CUDA_CHECK(cudaGetLastError());

                    DeviceVector<Data64> output_memory(gk.galoiskey_size_,
                                                       options.stream_);

                    galoiskey_gen_II_kernel<<<dim3((context_->n >> 8),
                                                   context_->Q_prime_size, 1),
                                              256, 0, options.stream_>>>(
                        output_memory.data(), sk.data(), error_poly, a_poly,
                        context_->modulus_->data(), context_->factor_->data(),
                        gk.galois_elt_zero,
                        context_->Sk_pair_leveled->operator[](0).data(),
                        context_->n_power, context_->Q_prime_size,
                        context_->d_leveled->operator[](0), context_->Q_size,
                        context_->P_size);
                    HEONGPU_CUDA_CHECK(cudaGetLastError());

                    if (detail::stored_type(options.storage_) ==
                        storage_type::device)
                    {
                        gk.zero_device_location_ = std::move(output_memory);
                    }
                    else
                    {
                        gk.zero_host_location_ =
                            HostVector<Data64>(gk.galoiskey_size_);
                        cudaMemcpyAsync(
                            gk.zero_host_location_.data(), output_memory.data(),
                            gk.galoiskey_size_ * sizeof(Data64),
                            cudaMemcpyDeviceToHost, options.stream_);
                        HEONGPU_CUDA_CHECK(cudaGetLastError());
                    }
                }
                else
                {
                    for (auto& galois_ : gk.custom_galois_elt)
                    {
                        RandomNumberGenerator::instance()
                            .modular_gaussian_random_number_generation(
                                error_std_dev, error_poly,
                                context_->modulus_->data(), context_->n_power,
                                context_->Q_prime_size,
                                context_->d_leveled->operator[](0),
                                options.stream_);

                        // The errors of BGV are multiples of t.
                        error_plain_modulus_kernel<<<
                            dim3((context_->n >> 8), context_->Q_prime_size,
                                 context_->d_leveled->operator[](0)),
                            256, 0, options.stream_>>>(
                            error_poly, context_->modulus_->data(),
                            context_->plain_modulus_.value, context_->n_power,
                            context_->Q_prime_size);
                        HEONGPU_CUDA_CHECK(cudaGetLastError());

                        gpuntt::ntt_rns_configuration<Data64> cfg_ntt = {
                            .n_power = context_->n_power,
                            .ntt_type = gpuntt::FORWARD,
                            .ntt_layout = gpuntt::PerPolynomial,
                            .reduction_poly =
                                gpuntt::ReductionPolynomial::X_N_plus,
                            .stream = options.stream_};

                        gpuntt::GPU_NTT_Inplace(
                            error_poly, context_->ntt_table_->data(),
                            context_->modulus_->data(), cfg_ntt,
                            context_->d_leveled->operator[](0) *
                                context_->Q_prime_size,
                            context_->Q_prime_size);
                        HEONGPU_CUDA_CHECK(cudaGetLastError());

                        int inv_galois = modInverse(galois_, 2 * context_->n);

                        DeviceVector<Data64> output_memory(gk.galoiskey_size_,
                                                           options.stream_);

                        galoiskey_gen_II_kernel<<<
                            dim3((context_->n >> 8), context_->Q_prime_size, 1),
                            256, 0, options.stream_>>>(
                            output_memory.data(), sk.data(), error_poly, a_poly,
                            context_->modulus_->data(),
                            context_->factor_->data(), inv_galois,
                            context_->Sk_pair_leveled->operator[](0).data(),
                            context_->n_power, context_->Q_prime_size,
                            context_->d_leveled->operator[](0),
                            context_->Q_size, context_->P_size);
                        HEONGPU_CUDA_CHECK(cudaGetLastError());

                        if (detail::stored_type(options.storage_) ==
                            storage_type::device)
                        {
                            gk.device_location_[galois_] =
                                std::move(output_memory);
                        }
                        else
                        {
                            gk.host_location_[galois_] =
                                HostVector<Data64>(gk.galoiskey_size_);
                            cudaMemcpyAsync(gk.host_location_[galois_].data(),
                                            output_memory.data(),
                                            gk.galoiskey_size_ * sizeof(Data64),
                                            cudaMemcpyDeviceToHost,
                                            options.stream_);
                            HEONGPU_CUDA_CHECK(cudaGetLastError());
                        }
                    }

                    // Columns Rotate
                    RandomNumberGenerator::instance()
                        .modular_gaussian_random_number_generation(
                            error_std_dev, error_poly,
                            context_->modulus_->data(), context_->n_power,
                            context_->Q_prime_size,
                            context_->d_leveled->operator[](0),
                            options.stream_);

                    // The errors of BGV are multiples of t.
                    error_plain_modulus_kernel<<<
                        dim3((context_->n >> 8), context_->Q_prime_size,
                             context_->d_leveled->operator[](0)),
                        256, 0, options.stream_>>>(
                        error_poly, context_->modulus_->data(),
                        context_->plain_modulus_.value, context_->n_power,
                        context_->Q_prime_size);
                    HEONGPU_CUDA_CHECK(cudaGetLastError());

                    gpuntt::ntt_rns_configuration<Data64> cfg_ntt = {
                        .n_power = context_->n_power,
                        .ntt_type = gpuntt::FORWARD,
                        .ntt_layout = gpuntt::PerPolynomial,
                        .reduction_poly = gpuntt::ReductionPolynomial::X_N_plus,
                        .stream = options.stream_};

                    gpuntt::GPU_NTT_Inplace(error_poly,
                                            context_->ntt_table_->data(),
                                            context_->modulus_->data(), cfg_ntt,
                                            context_->d_leveled->operator[](0) *
                                                context_->Q_prime_size,
                                            context_->Q_prime_size);
                    HEONGPU_CUDA_CHECK(cudaGetLastError());

                    DeviceVector<Data64> output_memory(gk.galoiskey_size_,
                                                       options.stream_);

                    galoiskey_gen_II_kernel<<<dim3((context_->n >> 8),
                                                   context_->Q_prime_size, 1),
                                              256, 0, options.stream_>>>(
                        output_memory.data(), sk.data(), error_poly, a_poly,
                        context_->modulus_->data(), context_->factor_->data(),
                        gk.galois_elt_zero,
                        context_->Sk_pair_leveled->operator[](0).data(),
                        context_->n_power, context_->Q_prime_size,
                        context_->d_leveled->operator[](0), context_->Q_size,
                        context_->P_size);
                    HEONGPU_CUDA_CHECK(cudaGetLastError());

                    if (detail::stored_type(options.storage_) ==
                        storage_type::device)
                    {
                        gk.zero_device_location_ = std::move(output_memory);
                    }
                    else
                    {
                        gk.zero_host_location_ =
                            HostVector<Data64>(gk.galoiskey_size_);
                        cudaMemcpyAsync(
                            gk.zero_host_location_.data(), output_memory.data(),
                            gk.galoiskey_size_ * sizeof(Data64),
                            cudaMemcpyDeviceToHost, options.stream_);
                        HEONGPU_CUDA_CHECK(cudaGetLastError());
                    }
                }

                gk.galois_key_generated_ = true;
                gk.storage_type_ = detail::stored_type(options.storage_);
            },
            options, false);
    }

    __host__ void HEMultiPartyManager<Scheme::BGV>::generate_galois_key_stage_2(
        std::vector<MultipartyGaloiskey<Scheme::BGV>>& all_gk,
        Galoiskey<Scheme::BGV>& gk, const ExecutionOptions& options)
    {
        int participant_count = all_gk.size();

        if (participant_count == 0)
        {
            throw std::invalid_argument(
                "No participant to generate common galois!");
        }

        for (int i = 0; i < participant_count; i++)
        {
            if ((gk.customized != all_gk[i].customized) ||
                (gk.group_order_ != all_gk[i].group_order_))
            {
                throw std::invalid_argument(
                    "MultipartyGaloiskey context is not valid || "
                    "MultipartyGaloiskey is not generated!");
            }
        }

        for (int i = 0; i < participant_count; i++)
        {
            if (!all_gk[i].galois_key_generated_)
            {
                throw std::invalid_argument(
                    "MultipartyGaloiskey is not generated!");
            }
        }

        std::vector<storage_type> input_storage_types;
        for (int i = 0; i < participant_count; i++)
        {
            input_storage_types.push_back(all_gk[i].storage_type_);

            if (all_gk[i].storage_type_ == storage_type::device)
            {
                for (const auto& pair : all_gk[i].device_location_)
                {
                    if (pair.second.size() < all_gk[i].galoiskey_size_)
                    {
                        throw std::invalid_argument(
                            "MultipartyGaloiskeys size is not valid || "
                            "MultipartyGaloiskeys is not generated!");
                    }
                }
            }
            else
            {
                for (const auto& pair : all_gk[i].host_location_)
                {
                    if (pair.second.size() < all_gk[i].galoiskey_size_)
                    {
                        throw std::invalid_argument(
                            "MultipartyGaloiskeys size is not valid || "
                            "MultipartyGaloiskeys is not generated!");
                    }
                }

                all_gk[i].store_in_device();
            }
        }

        int dimension;
        dimension = gk.d_;

        for (auto& galois : gk.galois_elt)
        {
            DeviceVector<Data64> output_memory(gk.galoiskey_size_,
                                               options.stream_);

            multi_party_galoiskey_gen_kernel<<<dim3((context_->n >> 8),
                                                    context_->Q_prime_size, 1),
                                               256, 0, options.stream_>>>(
                output_memory.data(),
                all_gk[0].device_location_[galois.second].data(),
                context_->modulus_->data(), context_->n_power,
                context_->Q_prime_size, dimension, true);
            HEONGPU_CUDA_CHECK(cudaGetLastError());

            for (int i = 1; i < participant_count; i++)
            {
                multi_party_galoiskey_gen_kernel<<<
                    dim3((context_->n >> 8), context_->Q_prime_size, 1), 256, 0,
                    options.stream_>>>(
                    output_memory.data(),
                    all_gk[i].device_location_[galois.second].data(),
                    context_->modulus_->data(), context_->n_power,
                    context_->Q_prime_size, dimension, false);
                HEONGPU_CUDA_CHECK(cudaGetLastError());
            }

            if (detail::stored_type(options.storage_) == storage_type::device)
            {
                gk.device_location_[galois.second] = std::move(output_memory);
            }
            else
            {
                gk.host_location_[galois.second] =
                    HostVector<Data64>(gk.galoiskey_size_);
                cudaMemcpyAsync(gk.host_location_[galois.second].data(),
                                output_memory.data(),
                                gk.galoiskey_size_ * sizeof(Data64),
                                cudaMemcpyDeviceToHost, options.stream_);
                HEONGPU_CUDA_CHECK(cudaGetLastError());
            }
        }

        DeviceVector<Data64> output_memory(gk.galoiskey_size_, options.stream_);

        multi_party_galoiskey_gen_kernel<<<dim3((context_->n >> 8),
                                                context_->Q_prime_size, 1),
                                           256, 0, options.stream_>>>(
            output_memory.data(), all_gk[0].zero_device_location_.data(),
            context_->modulus_->data(), context_->n_power,
            context_->Q_prime_size, dimension, true);
        HEONGPU_CUDA_CHECK(cudaGetLastError());

        for (int i = 1; i < participant_count; i++)
        {
            multi_party_galoiskey_gen_kernel<<<dim3((context_->n >> 8),
                                                    context_->Q_prime_size, 1),
                                               256, 0, options.stream_>>>(
                output_memory.data(), all_gk[i].zero_device_location_.data(),
                context_->modulus_->data(), context_->n_power,
                context_->Q_prime_size, dimension, false);
            HEONGPU_CUDA_CHECK(cudaGetLastError());
        }

        if (detail::stored_type(options.storage_) == storage_type::device)
        {
            gk.zero_device_location_ = std::move(output_memory);
        }
        else
        {
            gk.zero_host_location_ = HostVector<Data64>(gk.galoiskey_size_);
            cudaMemcpyAsync(gk.zero_host_location_.data(), output_memory.data(),
                            gk.galoiskey_size_ * sizeof(Data64),
                            cudaMemcpyDeviceToHost, options.stream_);
            HEONGPU_CUDA_CHECK(cudaGetLastError());
        }

        if (options.keep_initial_condition_)
        {
            for (int i = 0; i < participant_count; i++)
            {
                if (input_storage_types[i] == storage_type::device)
                {
                    // pass
                }
                else
                {
                    all_gk[i].store_in_host();
                }
            }
        }

        gk.storage_type_ = detail::stored_type(options.storage_);
    }

    __host__ void HEMultiPartyManager<Scheme::BGV>::partial_decrypt_stage_1(
        Ciphertext<Scheme::BGV>& ciphertext, Secretkey<Scheme::BGV>& sk,
        Ciphertext<Scheme::BGV>& partial_ciphertext, const cudaStream_t stream)
    {
        int current_decomp_count = context_->Q_size - ciphertext.depth_;

        Data64* ct0 = ciphertext.data();
        Data64* ct1 =
            ciphertext.data() + (current_decomp_count << context_->n_power);

        DeviceVector<Data64> output_memory(
            (2 * context_->n * current_decomp_count), stream);

        sk_multiplication<<<dim3((context_->n >> 8), current_decomp_count, 1),
                            256, 0, stream>>>(
            ct1, sk.data(),
            output_memory.data() + (current_decomp_count << context_->n_power),
            context_->modulus_->data(), context_->n_power, context_->Q_size);
        HEONGPU_CUDA_CHECK(cudaGetLastError());

        DeviceVector<Data64> error_poly(current_decomp_count * context_->n,
                                        stream);

        RandomNumberGenerator::instance()
            .modular_gaussian_random_number_generation(
                error_std_dev, error_poly.data(), context_->modulus_->data(),
                context_->n_power, current_decomp_count, 1, stream);

        // The errors of BGV are multiples of t.
        error_plain_modulus_kernel<<<dim3((context_->n >> 8),
                                          current_decomp_count, 1),
                                     256, 0, stream>>>(
            error_poly.data(), context_->modulus_->data(),
            context_->plain_modulus_.value, context_->n_power,
            current_decomp_count);
        HEONGPU_CUDA_CHECK(cudaGetLastError());

        gpuntt::ntt_rns_configuration<Data64> cfg_ntt = {
            .n_power = context_->n_power,
            .ntt_type = gpuntt::FORWARD,
            .ntt_layout = gpuntt::PerPolynomial,
            .reduction_poly = gpuntt::ReductionPolynomial::X_N_plus,
            .stream = stream};

        gpuntt::GPU_NTT_Inplace(error_poly.data(), context_->ntt_table_->data(),
                                context_->modulus_->data(), cfg_ntt,
                                current_decomp_count, current_decomp_count);

        // TODO: Optimize it!
        addition<<<dim3((context_->n >> 8), current_decomp_count, 1), 256, 0,
                   stream>>>(
            output_memory.data() + (current_decomp_count * context_->n),
            error_poly.data(),
            output_memory.data() + (current_decomp_count * context_->n),
            context_->modulus_->data(), context_->n_power);
        HEONGPU_CUDA_CHECK(cudaGetLastError());

        global_memory_replace_kernel<<<dim3((context_->n >> 8),
                                            current_decomp_count, 1),
                                       256, 0, stream>>>(
            ct0, output_memory.data(), context_->n_power);
        HEONGPU_CUDA_CHECK(cudaGetLastError());

        partial_ciphertext.memory_set(std::move(output_memory));
    }

    __host__ void HEMultiPartyManager<Scheme::BGV>::partial_decrypt_stage_2(
        std::vector<Ciphertext<Scheme::BGV>>& ciphertexts,
        Plaintext<Scheme::BGV>& plaintext, const cudaStream_t stream)
    {
        const int cipher_count = ciphertexts.size();
        const int depth = ciphertexts[0].depth_;
        const int count = context_->Q_size - depth;

        // ct0 + sum of the partial products c1 * s_i + t * e_i.
        DeviceVector<Data64> phase(context_->n * count, stream);
        Data64* ct0 = ciphertexts[0].data();
        Data64* ct1 = ciphertexts[0].data() + (count << context_->n_power);
        addition<<<dim3((context_->n >> 8), count, 1), 256, 0, stream>>>(
            ct0, ct1, phase.data(), context_->modulus_->data(),
            context_->n_power);
        HEONGPU_CUDA_CHECK(cudaGetLastError());

        for (int i = 1; i < cipher_count; i++)
        {
            Data64* ct1_i =
                ciphertexts[i].data() + (count << context_->n_power);
            addition<<<dim3((context_->n >> 8), count, 1), 256, 0, stream>>>(
                ct1_i, phase.data(), phase.data(), context_->modulus_->data(),
                context_->n_power);
            HEONGPU_CUDA_CHECK(cudaGetLastError());
        }

        // The phase modulo t, without the correction factor.
        DeviceVector<Data64> output_memory(context_->n, stream);
        decrypt_phase(phase.data(), output_memory.data(), depth,
                      OPERATOR64::modinv(ciphertexts[0].correction_factor_,
                                         context_->plain_modulus_),
                      stream);

        plaintext.memory_set(std::move(output_memory));
    }

    __host__ void HEMultiPartyManager<Scheme::BGV>::decrypt_phase(
        const Data64* phase, Data64* plain, int depth, Data64 factor_inverse,
        const cudaStream_t stream)
    {
        const int count = context_->Q_size - depth;
        int single = 0;
        for (int i = 0; i < depth; i++)
        {
            single += context_->Q_size - i;
        }

        DeviceVector<Data64> temp(3 * context_->n * count, stream);
        decryption_modt_ntt(
            phase, nullptr, plain, temp.data(), context_->intt_table_->data(),
            context_->modulus_->data(), context_->n_inverse_->data(),
            context_->Mi_inv_->data() + single,
            context_->Mi_mod_t_->data() + single, context_->Q_mod_t_[depth],
            context_->plain_modulus_, factor_inverse, count, context_->n_power,
            stream);
    }

    __host__ void
    HEMultiPartyManager<Scheme::BGV>::distributed_bootstrapping_stage1(
        Ciphertext<Scheme::BGV>& common, Ciphertext<Scheme::BGV>& output,
        Secretkey<Scheme::BGV>& secret_key, const RNGSeed& seed,
        const cudaStream_t stream)
    {
        const int count = context_->Q_size - common.depth_;

        // A uniform random polynomial M_i modulo t, lifted to Q.
        DeviceVector<Data64> random_message(context_->n, stream);
        RandomNumberGenerator::instance()
            .modular_uniform_random_number_generation(
                random_message.data(), context_->plain_modulus2_->data(),
                context_->n_power, 1, 1, stream);
        DeviceVector<Data64> random_message_rns(context_->n * context_->Q_size,
                                                stream);
        plain_lift_ntt(random_message.data(), 1, random_message_rns.data(),
                       context_->ntt_table_->data(), context_->modulus_->data(),
                       context_->plain_modulus_, context_->Q_size,
                       context_->n_power, stream);

        gpuntt::ntt_rns_configuration<Data64> cfg_ntt = {
            .n_power = context_->n_power,
            .ntt_type = gpuntt::FORWARD,
            .ntt_layout = gpuntt::PerPolynomial,
            .reduction_poly = gpuntt::ReductionPolynomial::X_N_plus,
            .stream = stream};

        DeviceVector<Data64> temp_vector(
            ((2 * context_->Q_size) + count) * context_->n, stream);
        Data64* error_poly0 = temp_vector.data();
        Data64* error_poly1 = error_poly0 + (count * context_->n);
        Data64* a_poly = error_poly1 + (context_->Q_size * context_->n);

        // The common random polynomial a (NTT domain).
        RandomNumberGenerator::instance().with_seed(
            seed, stream,
            [&]
            {
                RandomNumberGenerator::instance()
                    .modular_uniform_random_number_generation(
                        a_poly, context_->modulus_->data(), context_->n_power,
                        context_->Q_size, 1, stream);
            });

        // t * e0 at the level of the ciphertext and t * e1 at the top level.
        RandomNumberGenerator::instance()
            .modular_gaussian_random_number_generation(
                error_std_dev, error_poly0, context_->modulus_->data(),
                context_->n_power, count, 1, stream);
        RandomNumberGenerator::instance()
            .modular_gaussian_random_number_generation(
                error_std_dev, error_poly1, context_->modulus_->data(),
                context_->n_power, context_->Q_size, 1, stream);
        error_plain_modulus_kernel<<<dim3((context_->n >> 8), count, 1), 256, 0,
                                     stream>>>(
            error_poly0, context_->modulus_->data(),
            context_->plain_modulus_.value, context_->n_power, count);
        HEONGPU_CUDA_CHECK(cudaGetLastError());
        error_plain_modulus_kernel<<<
            dim3((context_->n >> 8), context_->Q_size, 1), 256, 0, stream>>>(
            error_poly1, context_->modulus_->data(),
            context_->plain_modulus_.value, context_->n_power,
            context_->Q_size);
        HEONGPU_CUDA_CHECK(cudaGetLastError());
        gpuntt::GPU_NTT_Inplace(error_poly0, context_->ntt_table_->data(),
                                context_->modulus_->data(), cfg_ntt, count,
                                count);
        gpuntt::GPU_NTT_Inplace(error_poly1, context_->ntt_table_->data(),
                                context_->modulus_->data(), cfg_ntt,
                                context_->Q_size, context_->Q_size);

        // h0 = c1 * s_i + t * e0 - M_i and h1 = -a * s_i + t * e1 + M_i.
        DeviceVector<Data64> output_memory(
            ((count + context_->Q_size) * context_->n), stream);
        Data64* ct1 = common.data() + (count << context_->n_power);
        col_boot_dec_mul_with_sk_ckks<<<dim3((context_->n >> 8),
                                             (count + context_->Q_size), 1),
                                        256, 0, stream>>>(
            ct1, a_poly, secret_key.data(), output_memory.data(),
            context_->modulus_->data(), context_->n_power, context_->Q_size,
            count);
        HEONGPU_CUDA_CHECK(cudaGetLastError());

        col_boot_add_random_and_errors_ckks<<<
            dim3((context_->n >> 8), (count + context_->Q_size), 1), 256, 0,
            stream>>>(output_memory.data(), error_poly0, error_poly1,
                      random_message_rns.data(), context_->modulus_->data(),
                      context_->n_power, context_->Q_size, count);
        HEONGPU_CUDA_CHECK(cudaGetLastError());

        output.memory_set(std::move(output_memory));
    }

    __host__ void
    HEMultiPartyManager<Scheme::BGV>::distributed_bootstrapping_stage2(
        std::vector<Ciphertext<Scheme::BGV>>& ciphertexts,
        Ciphertext<Scheme::BGV>& common, Ciphertext<Scheme::BGV>& output,
        const RNGSeed& seed, const cudaStream_t stream)
    {
        const int cipher_count = ciphertexts.size();
        const int count = context_->Q_size - common.depth_;

        // The sums of h0 and h1 of the participants.
        DeviceVector<Data64> h_memory(
            ((count + context_->Q_size) * context_->n), stream);
        Data64* h0 = h_memory.data();
        Data64* h1 = h_memory.data() + (count << context_->n_power);
        global_memory_replace_kernel<<<dim3((context_->n >> 8),
                                            count + context_->Q_size, 1),
                                       256, 0, stream>>>(ciphertexts[0].data(),
                                                         h0, context_->n_power);
        HEONGPU_CUDA_CHECK(cudaGetLastError());
        for (int i = 1; i < cipher_count; i++)
        {
            // h0 has count limbs, h1 the Q_size limbs from the first prime.
            addition<<<dim3((context_->n >> 8), count, 1), 256, 0, stream>>>(
                ciphertexts[i].data(), h0, h0, context_->modulus_->data(),
                context_->n_power);
            HEONGPU_CUDA_CHECK(cudaGetLastError());
            addition<<<dim3((context_->n >> 8), context_->Q_size, 1), 256, 0,
                       stream>>>(
                ciphertexts[i].data() + (count << context_->n_power), h1, h1,
                context_->modulus_->data(), context_->n_power);
            HEONGPU_CUDA_CHECK(cudaGetLastError());
        }

        // c0 + sum h0 = cf * m - sum M_i + t * e modulo t, with the
        // correction factor kept.
        DeviceVector<Data64> phase(context_->n * count, stream);
        addition<<<dim3((context_->n >> 8), count, 1), 256, 0, stream>>>(
            h0, common.data(), phase.data(), context_->modulus_->data(),
            context_->n_power);
        HEONGPU_CUDA_CHECK(cudaGetLastError());
        DeviceVector<Data64> masked_message(context_->n, stream);
        decrypt_phase(phase.data(), masked_message.data(), common.depth_, 1,
                      stream);

        // Its lift plus sum h1 at the top level: the sum of the M_i cancels,
        // and c1 = a.
        DeviceVector<Data64> output_memory(2 * context_->n * context_->Q_size,
                                           stream);
        Data64* o_c0 = output_memory.data();
        Data64* o_c1 =
            output_memory.data() + (context_->Q_size << context_->n_power);
        plain_lift_ntt(masked_message.data(), 1, o_c0,
                       context_->ntt_table_->data(), context_->modulus_->data(),
                       context_->plain_modulus_, context_->Q_size,
                       context_->n_power, stream);
        addition<<<dim3((context_->n >> 8), context_->Q_size, 1), 256, 0,
                   stream>>>(o_c0, h1, o_c0, context_->modulus_->data(),
                             context_->n_power);
        HEONGPU_CUDA_CHECK(cudaGetLastError());

        RandomNumberGenerator::instance().with_seed(
            seed, stream,
            [&]
            {
                RandomNumberGenerator::instance()
                    .modular_uniform_random_number_generation(
                        o_c1, context_->modulus_->data(), context_->n_power,
                        context_->Q_size, 1, stream);
            });

        output.memory_set(std::move(output_memory));
    }
} // namespace heongpu
