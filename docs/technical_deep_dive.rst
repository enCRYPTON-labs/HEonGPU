.. _technical_deep_dive:

Technical Deep Dive
===================

This section explores the advanced technical details of HEonGPU, focusing on the architectural decisions, algorithmic choices, and low-level optimization strategies that enable its high performance. The content is primarily derived from the extensive research detailed in the project's associated academic publications.

Library Architecture
--------------------

The performance of HEonGPU is rooted in its **"all-in-on-the-GPU"** design philosophy. Unlike hybrid models that may offload only the most intensive kernels, HEonGPU is designed to keep the entire computational workflow resident on the GPU. This strategy is a direct response to a critical observation: for many FHE workloads, the system is not purely compute-bound but becomes **memory-bound** due to the large size of ciphertexts. The latency of transferring these multi-megabyte data structures between host (CPU) and device (GPU) memory can easily negate any speedup gained from GPU computation. By keeping data resident on the GPU, HEonGPU minimizes this costly overhead.

This architecture is complemented by the use of **multiple CUDA streams**, which allows the GPU's scheduler to overlap memory transfers with computation and execute independent kernels concurrently. This maximizes hardware utilization and overall throughput, as detailed in the main architectural paper `ePrint 2024/1543 <https://eprint.iacr.org/2024/1543>`_.

Accelerating Polynomial Arithmetic: The Number Theoretic Transform (NTT)
------------------------------------------------------------------------

The most computationally intensive operation in lattice-based FHE is the multiplication of large-degree polynomials. HEonGPU accelerates this using the **Number Theoretic Transform (NTT)**, which allows two polynomials to be multiplied in quasi-linear time, :math:`O(N \log N)`. The research behind HEonGPU involved a systematic investigation into the most efficient GPU implementations of the NTT, with a focus on optimizing memory access patterns. Two primary algorithms were implemented and optimized:

* **radix2-CT (Merge) NTT**: Based on the recursive Cooley-Tukey FFT algorithm, this method processes the input vector in :math:`\log_2 N` sequential outer loop iterations.
* **4-Step NTT**: This algorithm reframes the 1D NTT as a series of smaller, independent 2D NTTs on a matrix representation of the polynomial coefficients.

The core of the optimization lies in a novel strategy for selecting CUDA launch parameters (kernel count, block size, and block shape) to create the most efficient memory access patterns for a given polynomial degree.

GPU-Specific NTT Optimizations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The NTT implementation in HEonGPU is not a direct port of CPU algorithms but a ground-up redesign for GPU architecture, as detailed in `ePrint 2023/1410 <https://eprint.iacr.org/2023/1410>`_. Key optimization strategies include:

* **Optimizing Kernel Launches**: Each kernel launch incurs significant overhead. The library minimizes launches by partitioning the :math:`\log_2 N` stages of the NTT across an optimal number of kernels, rather than launching a new kernel for each stage. This involves a trade-off: fewer kernels reduce launch overhead, but sometimes an additional kernel can enable a more favorable memory access pattern, leading to a net performance gain.
* **Coalesced Memory Access**: Kernels are structured so that threads within a warp (a group of 32 threads) access consecutive memory locations. This is achieved by carefully shaping thread blocks and grids into two dimensions, ensuring that threads processing related data are physically grouped to maximize memory bandwidth.
* **Efficient Shared Memory Use**: Fast, on-chip shared memory is used as a programmable cache. For stages of the NTT where threads within a block need to exchange data, that data is first loaded from slow global memory into fast shared memory, operated upon, and then written back. This dramatically reduces costly global memory traffic.
* **Optimal Block Size and Occupancy**: While a CUDA thread block can contain up to 1024 threads, using the maximum is not always optimal. A smaller block size (e.g., 256 threads) can lead to higher *occupancy*—the ratio of active warps to the maximum possible on a Streaming Multiprocessor (SM). Higher occupancy allows the GPU to hide memory latency more effectively by switching to other active warps while one is stalled waiting for data. Experiments showed that a block size of 256 often provides the best balance of parallelism and resource utilization.

Key-Switching Optimizations
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Key-switching is a fundamental primitive used in operations like relinearization (after multiplication) and rotations. It is computationally expensive and has been a major focus of optimization. Two key-switching methods are analyzed in `ePrint 2025/124 <https://eprint.iacr.org/2025/124>`_:

* **Method I (Fan-Vercauteren)**: The classical approach: every prime of the ciphertext modulus is one digit of the decomposition.
* **Method II (Hybrid Key Switching)**: Groups the primes into digits of several primes, which reduces the number of NTTs and Hadamard products compared to Method I, at the cost of extra base conversion operations. This method is generally faster on GPUs where the NTT acceleration is significant.

Method I is Method II with digits of one prime, so HEonGPU implements one hybrid key switching. The digits have as many primes as the P modulus; with one P prime this is Method I, with the kernels specialized for it.

Memory Management with RAPIDS Memory Manager (RMM)
----------------------------------------------------

To handle the frequent allocation and deallocation of large memory blocks for ciphertexts and keys, HEonGPU integrates the **RAPIDS Memory Manager (RMM)**.

* **Memory Pooling**: Instead of making expensive `cudaMalloc` and `cudaFree` calls for every object, RMM is used to create a large memory pool on the GPU at initialization (`rmm::pool_memory_resource`). Subsequent allocations are then serviced rapidly from this pool, reducing overhead and memory fragmentation.
* **Pinned Host Memory**: For the CPU-side memory pool, `rmm::mr::pinned_host_memory_resource` is used. Pinned memory is non-pageable and allows for much faster, asynchronous data transfers between the host and device.
* **Custom Vector Types**: The library uses custom vector classes, `heongpu::DeviceVector` and `heongpu::HostVector`, which are integrated with the RMM memory pools to provide a standard C++ vector-like interface while benefiting from the optimized memory management backend.

Decomposition of Homomorphic Operations
----------------------------------------

A high-level homomorphic operation, such as a BFV ciphertext multiplication, is decomposed into a sequence of distinct, individually optimized CUDA kernels. A typical workflow for multiplication includes:

1.  **Base Conversion Kernels**: As part of the Residue Number System (RNS) machinery, these kernels convert polynomial coefficients between different modular bases.
2.  **NTT Kernel**: Transforms the input ciphertexts into the evaluation domain using the highly optimized NTT implementation.
3.  **Element-wise Multiplication Kernel**: A simple but massively parallel kernel that performs the multiplication of the transformed polynomials.
4.  **Inverse NTT (INTT) Kernel**: Transforms the result back from the evaluation domain to the coefficient domain.
5.  **Relinearization Kernels**: The relinearization process itself is a complex operation involving key-switching, which is further decomposed into its own sequence of base conversions, NTTs, and other arithmetic kernels.

This modular decomposition allows the library to achieve massive parallelism and apply specific optimizations at every stage of the computation.

Kernel Fusion
-------------

HEonGPU runs the NTT inside its own kernels with the device API of GPU-NTT, so that element-wise and per-coefficient work happens while the coefficients are in shared memory, without a separate kernel that reads and writes them in global memory. For the ring sizes of HEonGPU (:math:`2^{12}` to :math:`2^{16}`) an NTT and an INTT take two stage kernels each. The first forward and the last inverse stage keep the same coefficients in each thread, and so do the last forward and the first inverse stage, which lets one kernel end a transform and start the next one.

* **Key switching** (relinearization, rotation, conjugation and key switching of BFV, BGV and CKKS) runs as:

  #. *ModUp in the first NTT stage*: each digit limb is lifted, or base-converted, to its prime while the first NTT stage loads it, so the decomposed digits are never written in coefficient form. The base conversion multiplies by precomputed Shoup constants of its matrix; a block converts a digit to several limbs one after the other, with the digit's values in registers.
  #. *Key products in the last NTT stage*: one kernel ends the NTT of the digits of a prime and accumulates their products with the key, so the digits in the NTT domain are never written; BFV also starts the INTT there.
  #. *ModDown*: CKKS divides by the P primes in the NTT domain. Only the P limbs are transformed back; the rounding term of each Q limb is computed from them and transformed in the first NTT stage, and the division, the addition of :math:`c_0` and the automorphism of a rotation happen in the last NTT stage. ModDown is affine in each Q limb, so this gives the same result as dividing in coefficient form. BGV divides the same way, as :math:`t \cdot \mathrm{ModDown}(t^{-1} x)`: the subtracted multiple of P is then divisible by :math:`t`, which keeps the message modulo :math:`t`. The factor :math:`t^{-1}` is folded into the :math:`n^{-1}` constants of the P limbs and the rounding terms are multiplied by :math:`t`. BFV divides in the last INTT stage. With several P primes the division steps multiply by Shoup constants that each block computes once for its limb.

* **Rescaling** of CKKS and **modulus switching** of BGV use the same ModDown with the last prime of the ciphertext.
* **CKKS multiplication with relinearization** (``multiply_relinearize`` and ``multiply_relinearize_rescale``) never writes the three components of the product: :math:`c_2 = a_1 b_1` is formed while the first INTT stage loads it, and :math:`c_0` and :math:`c_1` in the last NTT stage of ModDown. With rescaling, ModDown also divides by the last prime of the ciphertext: the limb of that prime is computed in coefficient form first, and the rounding terms of both divisions are transformed together, so the other limbs are read and written once. The results equal those of ``multiply``, ``relinearize_inplace`` and ``rescale_inplace``; the polynomial evaluation of bootstrapping, the inner product, the logic operators and the sessions use them.
* **BFV ciphertext multiplication** (BEHZ) extends both inputs to the Q and Bsk bases and multiplies them in the NTT domain: the Bsk limbs are converted from the Q limbs before the first NTT stage, one kernel per limb ends the NTT of the four input polynomials, forms the three components of the tensor product and starts their INTT, and the last INTT stage begins the scaling by :math:`t/Q`. The base conversions run several output limbs per thread with products by precomputed Shoup constants, without per-thread arrays.
* **BFV plaintext multiplication** lifts the plaintext to the ciphertext moduli in the first NTT stage and multiplies in the kernel that ends the forward and starts the inverse NTT.
* **CKKS encoding** rounds the slots after the special IFFT and reduces them to each prime in the first NTT stage.
* **Public-key encryption** multiplies :math:`u` by the public key in the last NTT stage of :math:`u`. CKKS then divides by P with the NTT-domain ModDown and adds the plaintext there; BFV starts the INTT in the same kernel and adds the error and the scaled plaintext in the last INTT stage, with the ModDown of key switching.
* **BFV decryption** multiplies by the secret key between the forward and the inverse NTT of :math:`c_1`. The last INTT stage adds :math:`c_0` and sums the scaled limbs mod :math:`t` and mod :math:`\gamma` over groups of primes; a small kernel adds the groups.
* **BGV encryption** divides :math:`u \cdot pk` by P with the ModDown of BGV, which also turns the error :math:`e` into :math:`t e`, and lifts the message, centered, to the ciphertext moduli while ModDown forms its rounding terms before their first NTT stage, so the message is never transformed on its own. **BGV decryption** forms :math:`c_0 + c_1 s` while the first INTT stage loads it; the last INTT stage converts the limbs of the centered value exactly to :math:`t`, with a sum of :math:`y_i / q_i` in double precision for the multiple of :math:`Q`, over groups of primes, and removes the correction factor.
* **CKKS decoding** composes the CRT value of each coefficient in shared memory, one thread per coefficient.

Hoisted rotations keep the digits in the NTT domain, since all rotations share them.

The linear transforms of bootstrapping (CoeffToSlot and SlotToCoeff) use baby-step giant-step with the same building blocks:

* One kernel computes up to eight baby steps from one read of the digits: the key products, the addition of :math:`P \cdot c_0` and the automorphism, which in the NTT domain is a permutation of the slots.
* A giant step computes the inner product with the plaintext diagonals once for both components. :math:`u_1` is loaded into the first INTT stage, divided by P in coefficient form and decomposed. The last NTT stage of its digits forms the key products and adds :math:`u_0`; the same kernel applies the automorphism and adds the result to the sum of the giant steps.
* The polynomial evaluation multiplies each power by its encoded coefficient and adds it to the result in one kernel. Operands at different levels are read at the lower level instead of being copied and reduced one level at a time.
* The double-angle step of EvalMod, :math:`2x^2 - c` followed by the rescaling, is one ``multiply_relinearize_rescale`` whose ModDown also doubles the result and adds the constant. The Chebyshev powers :math:`T_{a+b} = 2 T_a T_b - T_{|a-b|}` are doubled, and :math:`T_{2a}` gets its constant, in the same kernel after the rescaling.

The fused kernels give the same results as the separate kernels, bit for bit.
