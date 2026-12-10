// Copyright 2024-2026 Alişah Özcan
// Copyright 2026 enCRYPTON-Labs
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#include <heongpu/host/bgv/context.cuh>
#include <heongpu/util/runtime.cuh>

namespace heongpu
{
    HEContextImpl<Scheme::BGV>::HEContextImpl(const sec_level_type sec_level)
    {
        if (!coeff_modulus_specified_)
        {
            scheme_ = scheme_type::bgv;
            sec_level_ = sec_level;
        }
        else
        {
            throw std::logic_error("Parameters cannot be changed after the "
                                   "coeff_modulus is specified!");
        }
    }

    void HEContextImpl<Scheme::BGV>::set_poly_modulus_degree(
        size_t poly_modulus_degree)
    {
        if ((!coeff_modulus_specified_) && (!poly_modulus_degree_specified_))
        {
            if (!is_power_of_two(poly_modulus_degree))
            {
                throw std::logic_error(
                    "Poly modulus degree have to be power of two");
            }

            if ((poly_modulus_degree > MAX_POLY_DEGREE) ||
                (poly_modulus_degree < MIN_POLY_DEGREE))
            {
                throw std::logic_error("Poly modulus degree is not supported");
            }

            n = poly_modulus_degree;
            n_power = int(log2l(n));

            poly_modulus_degree_specified_ = true;
        }
        else
        {
            throw std::logic_error("Poly modulus degree cannot be changed "
                                   "after the coeff_modulus is specified!");
        }
    }

    void HEContextImpl<Scheme::BGV>::set_coeff_modulus_bit_sizes(
        const std::vector<int>& log_Q_bases_bit_sizes,
        const std::vector<int>& log_P_bases_bit_sizes)
    {
        if ((!coeff_modulus_specified_) && (!context_generated_) &&
            (poly_modulus_degree_specified_))
        {
            if (log_P_bases_bit_sizes.empty())
            {
                throw std::logic_error(
                    "log_P_bases_bit_sizes cannot be empty!");
            }

            validate_key_switching_digits(log_Q_bases_bit_sizes,
                                          log_P_bases_bit_sizes);

            // Q' = Q x P
            Qprime_mod_bit_sizes_ = log_Q_bases_bit_sizes;
            Qprime_mod_bit_sizes_.insert(Qprime_mod_bit_sizes_.end(),
                                         log_P_bases_bit_sizes.begin(),
                                         log_P_bases_bit_sizes.end());

            Q_mod_bit_sizes_ = log_Q_bases_bit_sizes;
            P_mod_bit_sizes_ = log_P_bases_bit_sizes;

            total_coeff_bit_count = 0; // TODO: calculate it with prod
            for (int i = 0; i < Qprime_mod_bit_sizes_.size(); i++)
            {
                total_coeff_bit_count =
                    total_coeff_bit_count + Qprime_mod_bit_sizes_[i];
            }

            int max_coeff_bit_count = 0;
            switch (sec_level_)
            {
                case sec_level_type::none:
                    break;
                case sec_level_type::sec128:
                    max_coeff_bit_count = heongpu_128bit_std_parms(n);
                    break;
                case sec_level_type::sec192:
                    max_coeff_bit_count = heongpu_192bit_std_parms(n);
                    break;
                case sec_level_type::sec256:
                    max_coeff_bit_count = heongpu_256bit_std_parms(n);
                    break;
                default:
                    throw std::runtime_error(error_message(
                        "Invalid security level ", static_cast<int>(sec_level_),
                        "! Expected sec128, sec192 or sec256."));
                    break;
            }

            if ((max_coeff_bit_count < total_coeff_bit_count) &&
                (sec_level_ != sec_level_type::none))
            {
                throw std::runtime_error(
                    "Parameters do not align with the security recommendations "
                    "provided by the lattice-estimator");
            }

            // Q' bases size
            Q_prime_size = Qprime_mod_bit_sizes_.size();
            coeff_modulus = Q_prime_size; // not required

            // Q bases size
            Q_size = log_Q_bases_bit_sizes.size();

            // P bases size
            P_size = Q_prime_size - Q_size;

            prime_vector_ =
                generate_primes(n,
                                Qprime_mod_bit_sizes_); // prime_vector_

            for (int i = 0; i < prime_vector_.size(); i++)
            {
                base_q.push_back(prime_vector_[i].value);
            }

            coeff_modulus_specified_ = true;
        }
        else
        {
            throw std::logic_error("Coeff_modulus cannot be changed after the "
                                   "context is generated!");
        }
    }

    void HEContextImpl<Scheme::BGV>::set_coeff_modulus_values(
        const std::vector<Data64>& log_Q_bases,
        const std::vector<Data64>& log_P_bases)
    {
        if ((!coeff_modulus_specified_) && (!context_generated_) &&
            (poly_modulus_degree_specified_))
        {
            std::vector<int> log_Q_bases_bit_sizes;
            for (int i = 0; i < log_Q_bases.size(); i++)
            {
                log_Q_bases_bit_sizes.push_back(
                    calculate_bit_size(log_Q_bases[i]));
            }

            std::vector<int> log_P_bases_bit_sizes;
            for (int i = 0; i < log_P_bases.size(); i++)
            {
                log_P_bases_bit_sizes.push_back(
                    calculate_bit_size(log_P_bases[i]));
            }

            if (log_P_bases_bit_sizes.empty())
            {
                throw std::logic_error(
                    "log_P_bases_bit_sizes cannot be empty!");
            }

            validate_key_switching_digits(log_Q_bases_bit_sizes,
                                          log_P_bases_bit_sizes);

            // Q' = Q x P
            Qprime_mod_bit_sizes_ = log_Q_bases_bit_sizes;
            Qprime_mod_bit_sizes_.insert(Qprime_mod_bit_sizes_.end(),
                                         log_P_bases_bit_sizes.begin(),
                                         log_P_bases_bit_sizes.end());

            Q_mod_bit_sizes_ = log_Q_bases_bit_sizes;
            P_mod_bit_sizes_ = log_P_bases_bit_sizes;

            total_coeff_bit_count = 0; // TODO: calculate it with prod
            for (int i = 0; i < Qprime_mod_bit_sizes_.size(); i++)
            {
                total_coeff_bit_count =
                    total_coeff_bit_count + Qprime_mod_bit_sizes_[i];
            }

            int max_coeff_bit_count = 0;
            switch (sec_level_)
            {
                case sec_level_type::none:
                    break;
                case sec_level_type::sec128:
                    max_coeff_bit_count = heongpu_128bit_std_parms(n);
                    break;
                case sec_level_type::sec192:
                    max_coeff_bit_count = heongpu_192bit_std_parms(n);
                    break;
                case sec_level_type::sec256:
                    max_coeff_bit_count = heongpu_256bit_std_parms(n);
                    break;
                default:
                    throw std::runtime_error(error_message(
                        "Invalid security level ", static_cast<int>(sec_level_),
                        "! Expected sec128, sec192 or sec256."));
                    break;
            }

            if ((max_coeff_bit_count < total_coeff_bit_count) &&
                (sec_level_ != sec_level_type::none))
            {
                throw std::runtime_error(
                    "Parameters do not align with the security recommendations "
                    "provided by the lattice-estimator");
            }

            // Q' bases size
            Q_prime_size = Qprime_mod_bit_sizes_.size();
            coeff_modulus = Q_prime_size; // not required

            // Q bases size
            Q_size = log_Q_bases_bit_sizes.size();

            // P bases size
            P_size = Q_prime_size - Q_size;

            for (int i = 0; i < log_Q_bases.size(); i++)
            {
                Modulus64 mod_in(log_Q_bases[i]);
                prime_vector_.push_back(mod_in);
            }

            for (int i = 0; i < log_P_bases.size(); i++)
            {
                Modulus64 mod_in(log_P_bases[i]);
                prime_vector_.push_back(mod_in);
            }

            for (int i = 0; i < prime_vector_.size(); i++)
            {
                base_q.push_back(prime_vector_[i].value);
            }

            coeff_modulus_specified_ = true;
        }
        else
        {
            throw std::logic_error("coeff_modulus cannot be changed after the "
                                   "context is generated!");
        }
    }

    void HEContextImpl<Scheme::BGV>::set_coeff_modulus_default_values(
        int P_modulus_size)
    {
        if ((!coeff_modulus_specified_) && (!context_generated_) &&
            (poly_modulus_degree_specified_))
        {
            if (P_modulus_size < 1)
            {
                throw std::logic_error(
                    "P_modulus_size cannot be lower than 1!");
            }

            total_coeff_bit_count = 0;
            switch (sec_level_)
            {
                case sec_level_type::sec128:
                {
                    total_coeff_bit_count = heongpu_128bit_std_parms(n);
                    prime_vector_ =
                        defaultparams::get_128bit_sec_modulus().at(n);

                    int size = prime_vector_.size();
                    for (int i = 0; i < size - P_modulus_size; i++)
                    {
                        Q_mod_bit_sizes_.push_back(
                            int(log2(prime_vector_[i].value) + 1));
                    }

                    for (int i = size - P_modulus_size; i < size; i++)
                    {
                        P_mod_bit_sizes_.push_back(
                            int(log2(prime_vector_[i].value) + 1));
                    }
                }
                break;
                case sec_level_type::sec192:
                {
                    total_coeff_bit_count = heongpu_192bit_std_parms(n);
                    prime_vector_ =
                        defaultparams::get_192bit_sec_modulus().at(n);

                    int size = prime_vector_.size();
                    for (int i = 0; i < size - P_modulus_size; i++)
                    {
                        Q_mod_bit_sizes_.push_back(
                            int(log2(prime_vector_[i].value) + 1));
                    }

                    for (int i = size - P_modulus_size; i < size; i++)
                    {
                        P_mod_bit_sizes_.push_back(
                            int(log2(prime_vector_[i].value) + 1));
                    }
                }
                break;
                case sec_level_type::sec256:
                {
                    total_coeff_bit_count = heongpu_256bit_std_parms(n);
                    prime_vector_ =
                        defaultparams::get_256bit_sec_modulus().at(n);

                    int size = prime_vector_.size();
                    for (int i = 0; i < size - P_modulus_size; i++)
                    {
                        Q_mod_bit_sizes_.push_back(
                            int(log2(prime_vector_[i].value) + 1));
                    }

                    for (int i = size - P_modulus_size; i < size; i++)
                    {
                        P_mod_bit_sizes_.push_back(
                            int(log2(prime_vector_[i].value) + 1));
                    }
                }
                break;
                default:
                    throw std::runtime_error(error_message(
                        "Invalid security level ", static_cast<int>(sec_level_),
                        "! Expected sec128, sec192 or sec256."));
                    break;
            }

            // Q' bases size
            Q_prime_size = prime_vector_.size();
            coeff_modulus = Q_prime_size; // not required

            // Q bases size
            Q_size = Q_prime_size - P_modulus_size;

            // P bases size
            P_size = P_modulus_size;

            for (int i = 0; i < prime_vector_.size(); i++)
            {
                base_q.push_back(prime_vector_[i].value);
            }

            coeff_modulus_specified_ = true;
        }
        else
        {
            throw std::logic_error("Coeff_modulus cannot be changed after the "
                                   "context is generated!");
        }
    }

    void HEContextImpl<Scheme::BGV>::set_plain_modulus(const int plain_modulus)
    {
        if ((!context_generated_) && (!plain_modulus_specified_))
        {
            plain_modulus_ = Modulus64(plain_modulus);

            plain_modulus_specified_ = true;
        }
        else
        {
            throw std::logic_error("Plain modulus cannot be changed after the "
                                   "context is generated!");
        }
    }

    void HEContextImpl<Scheme::BGV>::validate_plain_modulus() const
    {
        const Data64 t = plain_modulus_.value;
        const Data64 two_n = Data64(2) * n;
        if ((t < 2) || !is_prime(t) || (((t - 1) % two_n) != 0))
        {
            throw ParameterError(
                error_message("Invalid plain modulus ", t,
                              "! Expected a prime t with t = 1 "
                              "mod ",
                              two_n, ", which batching needs."));
        }

        Data64 smallest_prime = prime_vector_[0].value;
        for (const Modulus64& prime : prime_vector_)
        {
            smallest_prime = std::min(smallest_prime, prime.value);
        }
        if (t >= smallest_prime)
        {
            throw ParameterError(error_message(
                "Invalid plain modulus ", t,
                "! Expected t smaller than every prime of Q and P, the "
                "smallest of which is ",
                smallest_prime, "."));
        }
    }

    void HEContextImpl<Scheme::BGV>::generate()
    {
        generate(MemoryPoolConfig::Defaults());
    }

    void
    HEContextImpl<Scheme::BGV>::generate(const MemoryPoolConfig& pool_config)
    {
        if ((!context_generated_) && (poly_modulus_degree_specified_) &&
            (plain_modulus_specified_) && (coeff_modulus_specified_))
        {
            validate_plain_modulus();

            // Memory pool, random number generator and kernel stack size.
            heongpu::initialize(pool_config);

            modulus_ = std::make_shared<DeviceVector<Modulus64>>(prime_vector_);

            std::vector<Data64> base_q_psi =
                generate_primitive_root_of_unity(n, prime_vector_);
            std::vector<Data64> Qprime_ntt_table =
                generate_ntt_table(base_q_psi, prime_vector_, n_power);
            std::vector<Data64> Qprime_intt_table =
                generate_intt_table(base_q_psi, prime_vector_, n_power);
            std::vector<Data64> Qprime_n_inverse =
                generate_n_inverse(n, prime_vector_);

            ntt_table_ =
                std::make_shared<DeviceVector<Data64>>(Qprime_ntt_table);

            intt_table_ =
                std::make_shared<DeviceVector<Data64>>(Qprime_intt_table);

            n_inverse_ =
                std::make_shared<DeviceVector<Data64>>(Qprime_n_inverse);

            std::vector<Data64> last_q_modinv =
                calculate_last_q_modinv(prime_vector_, Q_prime_size, P_size);
            std::vector<Data64> half = calculate_half(prime_vector_, P_size);
            std::vector<Data64> half_mod =
                calculate_half_mod(prime_vector_, half, Q_prime_size, P_size);
            std::vector<Data64> factor =
                calculate_factor(prime_vector_, Q_size, P_size);

            last_q_modinv_ =
                std::make_shared<DeviceVector<Data64>>(last_q_modinv);

            half_p_ = std::make_shared<DeviceVector<Data64>>(half);

            half_mod_ = std::make_shared<DeviceVector<Data64>>(half_mod);

            factor_ = std::make_shared<DeviceVector<Data64>>(factor);

            // Modulus switching parameters for all depths
            std::vector<Data64> rescale_last_q_modinv;
            std::vector<Data64> rescaled_half_mod;
            std::vector<Data64> rescaled_half;
            for (int j = 0; j < (Q_size - 1); j++)
            {
                int inner = (Q_size - 1) - j;
                rescaled_half.push_back(prime_vector_[inner].value >> 1);
                for (int i = 0; i < inner; i++)
                {
                    Data64 temp_ =
                        prime_vector_[inner].value % prime_vector_[i].value;
                    rescale_last_q_modinv.push_back(
                        OPERATOR64::modinv(temp_, prime_vector_[i]));
                    rescaled_half_mod.push_back(rescaled_half[j] %
                                                prime_vector_[i].value);
                }
            }

            rescaled_last_q_modinv_ =
                std::make_shared<DeviceVector<Data64>>(rescale_last_q_modinv);

            rescaled_half_mod_ =
                std::make_shared<DeviceVector<Data64>>(rescaled_half_mod);

            rescaled_half_ =
                std::make_shared<DeviceVector<Data64>>(rescaled_half);

            std::vector<Data64> Mi;
            std::vector<Data64> Mi_inv;
            std::vector<Data64> upper_half_threshold;
            std::vector<Data64> decryption_modulus;

            for (int i = 0; i < Q_size; i++)
            {
                int depth_Q_size = Q_size - i;

                // Mi
                std::vector<Data64> Mi_inner =
                    calculate_Mi(prime_vector_, depth_Q_size);
                for (int j = 0; j < depth_Q_size * depth_Q_size; j++)
                {
                    Mi.push_back(Mi_inner[j]);
                }

                // Mi_inv
                std::vector<Data64> Mi_inv_inner =
                    calculate_Mi_inv(prime_vector_, depth_Q_size);
                for (int j = 0; j < depth_Q_size; j++)
                {
                    Mi_inv.push_back(Mi_inv_inner[j]);
                }

                // upper_half_threshold
                std::vector<Data64> upper_half_threshold_inner =
                    calculate_upper_half_threshold(prime_vector_, depth_Q_size);
                for (int j = 0; j < depth_Q_size; j++)
                {
                    upper_half_threshold.push_back(
                        upper_half_threshold_inner[j]);
                }

                // decryption_modulus
                std::vector<Data64> M_inner =
                    calculate_M(prime_vector_, depth_Q_size);
                for (int j = 0; j < depth_Q_size; j++)
                {
                    decryption_modulus.push_back(M_inner[j]);
                }
            }

            Mi_ = std::make_shared<DeviceVector<Data64>>(Mi);

            Mi_inv_ = std::make_shared<DeviceVector<Data64>>(Mi_inv);

            upper_half_threshold_ =
                std::make_shared<DeviceVector<Data64>>(upper_half_threshold);

            decryption_modulus_ =
                std::make_shared<DeviceVector<Data64>>(decryption_modulus);

            // Plaintext modulus parameters
            Modulus64 plain_mod = plain_modulus_;

            Data64 plain_psi = find_minimal_primitive_root(2 * n, plain_mod);

            std::vector<Data64> plain_forward_table =
                generate_ntt_table({plain_psi}, {plain_mod}, n_power);
            std::vector<Data64> plain_inverse_table =
                generate_intt_table({plain_psi}, {plain_mod}, n_power);
            Data64 n_ = n;
            std::vector<Data64> plain_n_inverse;
            std::vector<Modulus64> plain_mod2;
            plain_n_inverse.push_back(OPERATOR64::modinv(n_, plain_mod));
            plain_mod2.push_back(plain_mod);

            plain_modulus2_ =
                std::make_shared<DeviceVector<Modulus64>>(plain_mod2);

            n_plain_inverse_ =
                std::make_shared<DeviceVector<Data64>>(plain_n_inverse);

            plain_ntt_tables_ =
                std::make_shared<DeviceVector<Data64>>(plain_forward_table);

            plain_intt_tables_ =
                std::make_shared<DeviceVector<Data64>>(plain_inverse_table);

            upper_threshold_ = (plain_mod.value + 1) >> 1;

            std::vector<Data64> plain_upper_half_increment;
            for (int i = 0; i < Q_size; i++)
            {
                plain_upper_half_increment.push_back(prime_vector_[i].value -
                                                     plain_mod.value);
            }

            upper_halfincrement_ = std::make_shared<DeviceVector<Data64>>(
                plain_upper_half_increment);

            prime_inverse_mod_t_.clear();
            for (int i = 0; i < Q_prime_size; i++)
            {
                Data64 prime_mod_t = prime_vector_[i].value % plain_mod.value;
                prime_inverse_mod_t_.push_back(
                    OPERATOR64::modinv(prime_mod_t, plain_mod));
            }

            prime_inverse_mod_t_device_ =
                std::make_shared<DeviceVector<Data64>>(prime_inverse_mod_t_);

            std::vector<Data64> n_t_inverse;
            for (int i = 0; i < Q_prime_size; i++)
            {
                Data64 t_inverse = OPERATOR64::modinv(
                    plain_mod.value % prime_vector_[i].value, prime_vector_[i]);
                n_t_inverse.push_back(OPERATOR64::mult(
                    Qprime_n_inverse[i], t_inverse, prime_vector_[i]));
            }

            n_t_inverse_ = std::make_shared<DeviceVector<Data64>>(n_t_inverse);

            std::vector<Data64> Mi_mod_t;
            Q_mod_t_.clear();
            level_bit_count_.clear();
            for (int depth = 0; depth < Q_size; depth++)
            {
                int count = Q_size - depth;
                Data64 Q_mod_t = 1;
                for (int i = 0; i < count; i++)
                {
                    Data64 Mi_t = 1;
                    for (int j = 0; j < count; j++)
                    {
                        if (j != i)
                        {
                            Mi_t = OPERATOR64::mult(
                                Mi_t, prime_vector_[j].value % plain_mod.value,
                                plain_mod);
                        }
                    }
                    Mi_mod_t.push_back(Mi_t);
                    Q_mod_t = OPERATOR64::mult(
                        Q_mod_t, prime_vector_[i].value % plain_mod.value,
                        plain_mod);
                }
                Q_mod_t_.push_back(Q_mod_t);

                std::vector<Data64> M = calculate_M(prime_vector_, count);
                level_bit_count_.push_back(
                    calculate_big_integer_bit_count(M.data(), M.size()));
            }

            Mi_mod_t_ = std::make_shared<DeviceVector<Data64>>(Mi_mod_t);

            // Key switching parameters for all levels
            KeySwitchParameterGenerator pool_bgv(n, base_q, P_size, scheme_);

            d_leveled = std::make_shared<std::vector<int>>(pool_bgv.level_d_);

            std::vector<std::vector<Data64>>
                base_change_matrix_D_to_Qtilda_vec =
                    pool_bgv.level_base_change_matrix_D_to_Qtilda();

            std::vector<std::vector<Data64>> Mi_inv_D_to_Qtilda_vec =
                pool_bgv.level_Mi_inv_D_to_Qtilda();

            std::vector<std::vector<Data64>> prod_D_to_Qtilda_vec =
                pool_bgv.level_prod_D_to_Qtilda();

            std::vector<std::vector<int>> I_j_vec = pool_bgv.level_I_j();

            std::vector<std::vector<int>> I_location_vec =
                pool_bgv.level_I_location();

            std::vector<std::vector<int>> Sk_pair_new_vec =
                pool_bgv.level_sk_pair();

            base_change_matrix_D_to_Qtilda_leveled =
                std::make_shared<std::vector<DeviceVector<Data64>>>();
            Mi_inv_D_to_Qtilda_leveled =
                std::make_shared<std::vector<DeviceVector<Data64>>>();
            prod_D_to_Qtilda_leveled =
                std::make_shared<std::vector<DeviceVector<Data64>>>();
            base_change_matrix_D_to_Qtilda_leveled_shoup =
                std::make_shared<std::vector<DeviceVector<Data64>>>();
            prod_D_to_Qtilda_leveled_shoup =
                std::make_shared<std::vector<DeviceVector<Data64>>>();
            I_j_leveled = std::make_shared<std::vector<DeviceVector<int>>>();
            I_location_leveled =
                std::make_shared<std::vector<DeviceVector<int>>>();
            Sk_pair_leveled =
                std::make_shared<std::vector<DeviceVector<int>>>();

            for (int pool_lp = 0;
                 pool_lp < base_change_matrix_D_to_Qtilda_vec.size(); pool_lp++)
            {
                DeviceVector<Data64>
                    base_change_matrix_D_to_Qtilda_leveled_inner(
                        base_change_matrix_D_to_Qtilda_vec[pool_lp]);
                DeviceVector<Data64> Mi_inv_D_to_Qtilda_leveled_inner(
                    Mi_inv_D_to_Qtilda_vec[pool_lp]);
                DeviceVector<Data64> prod_D_to_Qtilda_leveled_inner(
                    prod_D_to_Qtilda_vec[pool_lp]);

                base_change_matrix_D_to_Qtilda_leveled->push_back(
                    std::move(base_change_matrix_D_to_Qtilda_leveled_inner));
                Mi_inv_D_to_Qtilda_leveled->push_back(
                    std::move(Mi_inv_D_to_Qtilda_leveled_inner));
                prod_D_to_Qtilda_leveled->push_back(
                    std::move(prod_D_to_Qtilda_leveled_inner));

                std::vector<Data64> matrix_shoup;
                std::vector<Data64> prod_shoup;
                if (P_size > 1)
                    decomposition_shoup_tables(
                        base_change_matrix_D_to_Qtilda_vec[pool_lp],
                        prod_D_to_Qtilda_vec[pool_lp], prime_vector_,
                        I_j_vec[pool_lp], I_location_vec[pool_lp],
                        Q_size - pool_lp, Q_prime_size - pool_lp, pool_lp,
                        matrix_shoup, prod_shoup);
                base_change_matrix_D_to_Qtilda_leveled_shoup->emplace_back(
                    matrix_shoup);
                prod_D_to_Qtilda_leveled_shoup->emplace_back(prod_shoup);

                DeviceVector<int> I_j_vec_inner(I_j_vec[pool_lp]);
                DeviceVector<int> I_location_vec_inner(I_location_vec[pool_lp]);
                DeviceVector<int> Sk_pair_new_vec_inner(
                    Sk_pair_new_vec[pool_lp]);

                I_j_leveled->push_back(std::move(I_j_vec_inner));
                I_location_leveled->push_back(std::move(I_location_vec_inner));
                Sk_pair_leveled->push_back(std::move(Sk_pair_new_vec_inner));
            }

            context_id_ = context_identity(static_cast<int>(scheme_), n,
                                           prime_vector_, plain_modulus_.value);
            context_generated_ = true;
        }
        else
        {
            throw std::runtime_error("Context is already generated!");
        }
    }

    void HEContextImpl<Scheme::BGV>::print_parameters(std::ostream& os) const
    {
        if (context_generated_)
        {
            std::string scheme_string = "BGV";
            os << "==== HEonGPU a GPU Based Homomorphic Encryption "
                  "Library ====\n"
               << std::endl;
            os << "Encryption parameters:" << std::endl;
            os << "-->   scheme: " << scheme_string << std::endl;
            os << "-->   poly_modulus_degree: " << n << std::endl;
            os << "-->   Q_tilda size: Q( ";

            for (std::size_t i = 0; i < Q_mod_bit_sizes_.size() - 1; i++)
            {
                os << Q_mod_bit_sizes_[i] << " + ";
            }
            os << Q_mod_bit_sizes_.back();
            os << " ) + P( ";
            for (std::size_t i = 0; i < P_mod_bit_sizes_.size() - 1; i++)
            {
                os << P_mod_bit_sizes_[i] << " + ";
            }
            os << P_mod_bit_sizes_.back();
            os << " ) bits" << std::endl;

            os << "-->   plain_modulus: " << plain_modulus_.value << std::endl;

            os << std::endl;
        }
        else
        {
            os << "Parameters is not generated yet!" << std::endl;
        }
    }

    void HEContextImpl<Scheme::BGV>::save(std::ostream& os,
                                          serialization_format format) const
    {
        if ((poly_modulus_degree_specified_) && (coeff_modulus_specified_) &&
            (plain_modulus_specified_))
        {
            detail::write_serialization_header(
                os, format, detail::serialized_object::context, scheme_,
                context_id_);

            os.write((char*) &scheme_, sizeof(scheme_));

            os.write((char*) &sec_level_, sizeof(sec_level_));

            detail::write_keyswitching_byte(os);

            os.write((char*) &n, sizeof(n));

            os.write((char*) &n_power, sizeof(n_power));

            os.write((char*) &coeff_modulus, sizeof(coeff_modulus));

            os.write((char*) &total_coeff_bit_count,
                     sizeof(total_coeff_bit_count));

            os.write((char*) &Q_prime_size, sizeof(Q_prime_size));

            os.write((char*) &Q_size, sizeof(Q_size));

            os.write((char*) &P_size, sizeof(P_size));

            uint32_t prime_vector_count = prime_vector_.size();
            os.write((char*) &prime_vector_count, sizeof(prime_vector_count));
            os.write((char*) prime_vector_.data(),
                     sizeof(Modulus64) * prime_vector_count);

            uint32_t base_q_count = base_q.size();
            os.write((char*) &base_q_count, sizeof(base_q_count));
            os.write((char*) base_q.data(), sizeof(Data64) * base_q_count);

            uint32_t Qprime_mod_bit_sizes_count = Qprime_mod_bit_sizes_.size();
            os.write((char*) &Qprime_mod_bit_sizes_count,
                     sizeof(Qprime_mod_bit_sizes_count));
            os.write((char*) Qprime_mod_bit_sizes_.data(),
                     sizeof(int) * Qprime_mod_bit_sizes_count);

            uint32_t Q_mod_bit_sizes_count = Q_mod_bit_sizes_.size();
            os.write((char*) &Q_mod_bit_sizes_count,
                     sizeof(Q_mod_bit_sizes_count));
            os.write((char*) Q_mod_bit_sizes_.data(),
                     sizeof(int) * Q_mod_bit_sizes_count);

            uint32_t P_mod_bit_sizes_count = P_mod_bit_sizes_.size();
            os.write((char*) &P_mod_bit_sizes_count,
                     sizeof(P_mod_bit_sizes_count));
            os.write((char*) P_mod_bit_sizes_.data(),
                     sizeof(int) * P_mod_bit_sizes_count);

            os.write((char*) &plain_modulus_, sizeof(plain_modulus_));
        }
        else
        {
            throw std::runtime_error(
                "Context has no enough parameters to serialize!");
        }
    }

    void HEContextImpl<Scheme::BGV>::load(std::istream& is)
    {
        if ((!context_generated_))
        {
            const std::uint64_t loaded_context_id =
                detail::read_serialization_header(
                    is, detail::serialized_object::context, scheme_type::bgv);
            detail::validate_loaded_context_identity(
                context_id_, loaded_context_id, "HEContext");

            is.read((char*) &scheme_, sizeof(scheme_));

            is.read((char*) &sec_level_, sizeof(sec_level_));

            detail::read_keyswitching_byte(is, "HEContext");

            is.read((char*) &n, sizeof(n));

            is.read((char*) &n_power, sizeof(n_power));

            is.read((char*) &coeff_modulus, sizeof(coeff_modulus));

            is.read((char*) &total_coeff_bit_count,
                    sizeof(total_coeff_bit_count));

            is.read((char*) &Q_prime_size, sizeof(Q_prime_size));

            is.read((char*) &Q_size, sizeof(Q_size));

            is.read((char*) &P_size, sizeof(P_size));

            uint32_t prime_vector_count;
            is.read((char*) &prime_vector_count, sizeof(prime_vector_count));
            prime_vector_.resize(prime_vector_count);
            is.read((char*) prime_vector_.data(),
                    sizeof(Modulus64) * prime_vector_count);

            uint32_t base_q_count;
            is.read((char*) &base_q_count, sizeof(base_q_count));
            base_q.resize(base_q_count);
            is.read((char*) base_q.data(), sizeof(Data64) * base_q_count);

            uint32_t Qprime_mod_bit_sizes_count;
            is.read((char*) &Qprime_mod_bit_sizes_count,
                    sizeof(Qprime_mod_bit_sizes_count));
            Qprime_mod_bit_sizes_.resize(Qprime_mod_bit_sizes_count);
            is.read((char*) Qprime_mod_bit_sizes_.data(),
                    sizeof(int) * Qprime_mod_bit_sizes_count);

            uint32_t Q_mod_bit_sizes_count;
            is.read((char*) &Q_mod_bit_sizes_count,
                    sizeof(Q_mod_bit_sizes_count));
            Q_mod_bit_sizes_.resize(Q_mod_bit_sizes_count);
            is.read((char*) Q_mod_bit_sizes_.data(),
                    sizeof(int) * Q_mod_bit_sizes_count);

            uint32_t P_mod_bit_sizes_count;
            is.read((char*) &P_mod_bit_sizes_count,
                    sizeof(P_mod_bit_sizes_count));
            P_mod_bit_sizes_.resize(P_mod_bit_sizes_count);
            is.read((char*) P_mod_bit_sizes_.data(),
                    sizeof(int) * P_mod_bit_sizes_count);

            is.read((char*) &plain_modulus_, sizeof(plain_modulus_));

            poly_modulus_degree_specified_ = true;
            coeff_modulus_specified_ = true;
            plain_modulus_specified_ = true;
            context_generated_ = false;

            this->generate();

            if (loaded_context_id != 0 && loaded_context_id != context_id_)
            {
                throw SerializationError(
                    "Corrupted HEContext binary! The parameters "
                    "do not match the context identity stored "
                    "with them.");
            }
        }
        else
        {
            throw std::runtime_error("Context has been already exist!");
        }
    }

    std::string HEContextImpl<Scheme::BGV>::to_string() const
    {
        if (!context_generated_)
        {
            return "HEContext<BGV>(not generated)";
        }
        std::ostringstream stream;
        auto bits = [&](const std::vector<int>& sizes)
        {
            for (std::size_t i = 0; i < sizes.size(); i++)
            {
                stream << (i == 0 ? "" : "+") << sizes[i];
            }
        };
        stream << "HEContext<BGV>(N=" << n << ", Q=";
        bits(Q_mod_bit_sizes_);
        stream << " bits, P=";
        bits(P_mod_bit_sizes_);
        stream << " bits, t=" << plain_modulus_.value
               << ", security=" << detail::name(sec_level_) << ", id=0x"
               << std::hex << context_id_ << ")";
        return stream.str();
    }

    std::ostream& operator<<(std::ostream& os,
                             const HEContextImpl<Scheme::BGV>& object)
    {
        return os << object.to_string();
    }

    std::ostream& operator<<(std::ostream& os,
                             const HEContext<Scheme::BGV>& context)
    {
        if (!context)
        {
            return os << "HEContext<BGV>(null)";
        }
        return os << *context;
    }

    template class HEContextImpl<Scheme::BGV>;

} // namespace heongpu
