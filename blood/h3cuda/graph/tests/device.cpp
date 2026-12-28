#include <cassert>
#include <cuda_runtime.h>

static int current, calls;
static cudaError_t result;
enum {
    cudaFuncAttributeMaxDynamicSharedMemorySize,
    cudaDevAttrComputeCapabilityMajor,
    cudaDevAttrMultiProcessorCount
};

cudaError_t cudaGetDevice(int *p) {
    *p = current;
    return current < 0 ? cudaErrorInvalidDevice : cudaSuccess;
}
cudaError_t cudaFuncSetAttribute(int kernel, int attribute, int bytes) {
    assert(kernel == 7 && attribute == cudaFuncAttributeMaxDynamicSharedMemorySize &&
           bytes == 65536);
    ++calls;
    return result;
}
cudaError_t cudaDeviceGetAttribute(int *, int, int);

#include "device.cuh"

int main() {
    Mmh3SharedMemory state{};
    auto configure = [&]() { return mmh3_configure_shared_memory(state, 7, 65536); };
    current = -1;
    assert(configure() == cudaErrorInvalidDevice && calls == 0);
    current = MMH3_MAX_DEVICES - 1;
    assert(configure() == cudaSuccess && configure() == cudaSuccess && calls == 1);
    current = MMH3_MAX_DEVICES;
    assert(configure() == cudaSuccess && calls == 2);
    result = cudaErrorLaunchFailure;
    assert(configure() == cudaErrorLaunchFailure && calls == 3);
    current = MMH3_MAX_DEVICES - 1;
    assert(configure() == cudaSuccess && calls == 3);
}
