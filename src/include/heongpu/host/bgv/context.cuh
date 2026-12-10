// Copyright 2024-2026 Alişah Özcan
// Copyright 2026 enCRYPTON-Labs
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0
// Developer: Alişah Özcan

#ifndef HEONGPU_BGV_CONTEXT_H
#define HEONGPU_BGV_CONTEXT_H

#include <heongpu/util/util.cuh>
#include <heongpu/util/schemes.h>
#include <heongpu/util/devicevector.cuh>
#include <heongpu/util/hostvector.cuh>
#include <heongpu/util/secstdparams.h>
#include <heongpu/util/defaultmodulus.hpp>
#include <heongpu/util/random.cuh>
#include <heongpu/util/memorypool.cuh>
#include <gmp.h>
#include <heongpu/kernel/contextpool.hpp>

#include <ostream>
#include <istream>

namespace heongpu
{
    template <> class HEContextImpl<Scheme::BGV>
    {
        template <Scheme S> friend class Secretkey;
        template <Scheme S> friend class Publickey;
        template <Scheme S> friend class MultipartyPublickey;
        template <Scheme S> friend class Plaintext;
        template <Scheme S> friend class Ciphertext;
        template <Scheme S> friend class Relinkey;
        template <Scheme S> friend class MultipartyRelinkey;
        template <Scheme S> friend class Galoiskey;
        template <Scheme S> friend class MultipartyGaloiskey;
        template <Scheme S> friend class Switchkey;
        template <Scheme S> friend class HEEncoder;
        template <Scheme S> friend class HEKeyGenerator;
        template <Scheme S> friend class HEEncryptor;
        template <Scheme S> friend class HEDecryptor;
        template <Scheme S> friend class HEOperator;
        template <Scheme S> friend class HEArithmeticOperator;
        template <Scheme S> friend class HELogicOperator;
        template <Scheme S> friend class HEMultiPartyManager;

      public:
        HEContextImpl(const sec_level_type = sec_level_type::sec128);

        void set_poly_modulus_degree(size_t poly_modulus_degree);

        void set_coeff_modulus_bit_sizes(
            const std::vector<int>& log_Q_bases_bit_sizes,
            const std::vector<int>& log_P_bases_bit_sizes);

        void set_coeff_modulus_values(const std::vector<Data64>& log_Q_bases,
                                      const std::vector<Data64>& log_P_bases);

        void set_coeff_modulus_default_values(int P_modulus_size);

        /**
         * @brief Sets the plaintext modulus t. generate() checks that t is a
         * prime with t = 1 mod 2N, which batching needs, and that t is
         * smaller than every prime of Q and P.
         */
        void set_plain_modulus(const int plain_modulus);

        void generate();
        void generate(const MemoryPoolConfig& pool_config);

        /**
         * @brief Writes the encryption parameters to os, std::cout by
         * default.
         */
        void print_parameters(std::ostream& os = std::cout) const;

        /**
         * @brief Returns a one line description, for example for logs and
         * error reports. Also written by operator<<.
         */
        std::string to_string() const;

        inline int get_poly_modulus_degree() const noexcept { return n; }

        inline sec_level_type get_security_level() const noexcept
        {
            return sec_level_;
        }

        inline int get_log_poly_modulus_degree() const noexcept
        {
            return n_power;
        }

        inline int get_ciphertext_modulus_count() const noexcept
        {
            return Q_size;
        }

        inline int get_key_modulus_count() const noexcept
        {
            return Q_prime_size;
        }

        inline Modulus64 get_plain_modulus() const noexcept
        {
            return plain_modulus_;
        }

        inline std::vector<Modulus64> get_key_modulus() const noexcept
        {
            return prime_vector_;
        }

        /**
         * @brief Returns the identity of the context, computed in generate()
         * from the parameters the objects of the context depend on. Contexts
         * generated from the same parameters have the same identity, and
         * objects can only be used with a context that has the identity of
         * the context they were created with. Returns 0 before generate().
         */
        inline std::uint64_t context_id() const noexcept { return context_id_; }

        void save(std::ostream& os,
                  serialization_format format = serialization_format::v2) const;

        void load(std::istream& is);

      private:
        // Throws ParameterError when the plaintext modulus does not fit the
        // ring size and the primes.
        void validate_plain_modulus() const;

        bool poly_modulus_degree_specified_ = false;
        bool coeff_modulus_specified_ = false;
        bool plain_modulus_specified_ = false;
        bool context_generated_ = false;
        std::uint64_t context_id_ = 0;

        scheme_type scheme_;
        sec_level_type sec_level_;

        int n;
        int n_power;

        int coeff_modulus;
        int total_coeff_bit_count;

        int Q_prime_size;
        int Q_size;
        int P_size;

        std::vector<Modulus64> prime_vector_;
        std::vector<Data64> base_q;

        std::vector<int> Qprime_mod_bit_sizes_;
        std::vector<int> Q_mod_bit_sizes_;
        std::vector<int> P_mod_bit_sizes_;

        Modulus64 plain_modulus_;

        std::shared_ptr<DeviceVector<Modulus64>> modulus_;
        std::shared_ptr<DeviceVector<Data64>> ntt_table_;
        std::shared_ptr<DeviceVector<Data64>> intt_table_;
        std::shared_ptr<DeviceVector<Data64>> n_inverse_;
        std::shared_ptr<DeviceVector<Data64>> last_q_modinv_;
        std::shared_ptr<DeviceVector<Data64>> half_p_;
        std::shared_ptr<DeviceVector<Data64>> half_mod_;
        std::shared_ptr<DeviceVector<Data64>> factor_;

        // Modulus switching parameters, for every level
        std::shared_ptr<DeviceVector<Data64>> rescaled_last_q_modinv_;
        std::shared_ptr<DeviceVector<Data64>> rescaled_half_;
        std::shared_ptr<DeviceVector<Data64>> rescaled_half_mod_;

        // CRT composition parameters, for every level
        std::shared_ptr<DeviceVector<Data64>> Mi_;
        std::shared_ptr<DeviceVector<Data64>> Mi_inv_;
        std::shared_ptr<DeviceVector<Data64>> upper_half_threshold_;
        std::shared_ptr<DeviceVector<Data64>> decryption_modulus_;

        // Plaintext modulus parameters
        std::shared_ptr<DeviceVector<Modulus64>> plain_modulus2_;
        std::shared_ptr<DeviceVector<Data64>> n_plain_inverse_;
        std::shared_ptr<DeviceVector<Data64>> plain_ntt_tables_;
        std::shared_ptr<DeviceVector<Data64>> plain_intt_tables_;

        // Lifting from t to Q: values from (t + 1) / 2 are negative and get
        // q_i - t added.
        Data64 upper_threshold_;
        std::shared_ptr<DeviceVector<Data64>> upper_halfincrement_;

        // p^-1 mod t for every prime p of Q and P, which dividing by p
        // multiplies the message with.
        std::vector<Data64> prime_inverse_mod_t_;
        std::shared_ptr<DeviceVector<Data64>> prime_inverse_mod_t_device_;

        // n^-1 * t^-1 modulo every prime of Q and P: ModDown of BGV
        // divides t^-1 * x by the dropped primes and multiplies by t.
        std::shared_ptr<DeviceVector<Data64>> n_t_inverse_;

        // Decryption modulo t, for every level as Mi_inv_: (Q_l / q_i) mod t
        // and Q_l mod t.
        std::shared_ptr<DeviceVector<Data64>> Mi_mod_t_;
        std::vector<Data64> Q_mod_t_;

        // Bit count of Q_l, for every depth.
        std::vector<int> level_bit_count_;

        // Key switching parameters, for every level
        std::shared_ptr<std::vector<int>> d_leveled;

        std::shared_ptr<std::vector<DeviceVector<Data64>>>
            base_change_matrix_D_to_Qtilda_leveled;
        std::shared_ptr<std::vector<DeviceVector<Data64>>>
            Mi_inv_D_to_Qtilda_leveled;
        std::shared_ptr<std::vector<DeviceVector<Data64>>>
            prod_D_to_Qtilda_leveled;
        // Shoup constants of the two tables above.
        std::shared_ptr<std::vector<DeviceVector<Data64>>>
            base_change_matrix_D_to_Qtilda_leveled_shoup;
        std::shared_ptr<std::vector<DeviceVector<Data64>>>
            prod_D_to_Qtilda_leveled_shoup;

        std::shared_ptr<std::vector<DeviceVector<int>>> I_j_leveled;
        std::shared_ptr<std::vector<DeviceVector<int>>> I_location_leveled;
        std::shared_ptr<std::vector<DeviceVector<int>>> Sk_pair_leveled;
    };

    std::ostream& operator<<(std::ostream& os,
                             const HEContextImpl<Scheme::BGV>& object);

    std::ostream& operator<<(std::ostream& os,
                             const HEContext<Scheme::BGV>& context);

} // namespace heongpu
#endif // HEONGPU_BGV_CONTEXT_H
