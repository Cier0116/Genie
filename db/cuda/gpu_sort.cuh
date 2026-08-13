#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "db/cuda/gpu_options.cuh"
#include "db/cuda/gpu_struct.cuh"

class GPUKeyValue {
 public:
  __host__ __device__ GPUKeyValue() : key{}, value{}, sequence(0) {}

  char key[kGPUInternalKeySize + 1];
  char value[kGPUValueRefSize + 1];
  uint64_t sequence;

  __host__ __device__ bool operator<(const GPUKeyValue& other) const;
  __host__ __device__ bool operator==(const GPUKeyValue& other) const;
};

void GPUSort(GPUKeyValue* key_value_d, size_t num_element);
size_t GPUUniqueByUserKey(GPUKeyValue* key_value_d, size_t num_element);
void GPUCollectDeadRootHandles(GPUKeyValue* key_value_d, size_t num_element,
                               std::vector<uint64_t>* dead_roots);

