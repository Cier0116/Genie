#include "db/cuda/gpu_sort.cuh"

#include <cstring>
#include <cuda_runtime.h>
#include <thrust/copy.h>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/sort.h>
#include <thrust/unique.h>

#include "db/cuda/gpu_coding.cuh"
#include "db/cuda/gpu_struct.cuh"

__host__ __device__ bool GPUKeyValue::operator<(const GPUKeyValue& other) const {
  const auto* p1 = reinterpret_cast<const unsigned char*>(key);
  const auto* p2 = reinterpret_cast<const unsigned char*>(other.key);
  for (size_t i = 0; i < kGPUUserKeySize; ++i) {
    if (p1[i] != p2[i]) return p1[i] < p2[i];
  }
  return sequence > other.sequence;
}

__host__ __device__ bool GPUKeyValue::operator==(const GPUKeyValue& other) const {
  const auto* p1 = reinterpret_cast<const unsigned char*>(key);
  const auto* p2 = reinterpret_cast<const unsigned char*>(other.key);
  for (size_t i = 0; i < kGPUUserKeySize; ++i) {
    if (p1[i] != p2[i]) return false;
  }
  return true;
}

void GPUSort(GPUKeyValue* key_value_d, size_t num_element) {
  thrust::sort(thrust::device, key_value_d, key_value_d + num_element);
}

size_t GPUUniqueByUserKey(GPUKeyValue* key_value_d, size_t num_element) {
  return thrust::unique(thrust::device, key_value_d, key_value_d + num_element) -
         key_value_d;
}

__global__ void CollectDuplicateFlagsKernel(const GPUKeyValue* kvs,
                                            uint64_t* dead_roots,
                                            size_t n) {
  const size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n) return;
  if (tid == 0) {
    dead_roots[tid] = 0;
    return;
  }

  bool same = true;
  for (size_t i = 0; i < kGPUUserKeySize; ++i) {
    if (kvs[tid].key[i] != kvs[tid - 1].key[i]) {
      same = false;
      break;
    }
  }
  if (!same) {
    dead_roots[tid] = 0;
    return;
  }
  dead_roots[tid] = GPUDecodeFixed64(kvs[tid].value + 1);
}

struct NonZero {
  __host__ __device__ bool operator()(uint64_t x) const { return x != 0; }
};

void GPUCollectDeadRootHandles(GPUKeyValue* key_value_d, size_t num_element,
                               std::vector<uint64_t>* dead_roots) {
  dead_roots->clear();
  if (num_element == 0) return;

  uint64_t* roots_d = nullptr;
  GPU_CHECK(cudaMalloc(&roots_d, sizeof(uint64_t) * num_element));
  const size_t block = 256;
  const size_t grid = (num_element + block - 1) / block;
  CollectDuplicateFlagsKernel<<<grid, block>>>(key_value_d, roots_d, num_element);
  GPU_CHECK(cudaGetLastError());
  GPU_CHECK(cudaDeviceSynchronize());

  thrust::device_ptr<uint64_t> begin(roots_d);
  thrust::device_vector<uint64_t> filtered(num_element);
  auto end = thrust::copy_if(thrust::device, begin, begin + num_element,
                             filtered.begin(), NonZero());
  const size_t n = static_cast<size_t>(end - filtered.begin());
  dead_roots->resize(n);
  if (n > 0) {
    GPU_CHECK(cudaMemcpy(dead_roots->data(),
                         thrust::raw_pointer_cast(filtered.data()),
                         sizeof(uint64_t) * n, cudaMemcpyDeviceToHost));
  }
  GPU_CHECK(cudaFree(roots_d));
}

