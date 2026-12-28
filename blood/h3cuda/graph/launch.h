#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

using Kernel = cudaError_t(const char *, void *const *, size_t, const uint32_t *, size_t, uint64_t,
                           unsigned, bool, cudaStream_t);
using Product = cudaError_t(const char *, void *const *, size_t, const uint32_t *, size_t, uint64_t,
                            unsigned, bool, cudaStream_t, cublasHandle_t);

Kernel launch_ops;
Kernel launch_attention;
Product launch_gemm;
Product launch_convolution;
