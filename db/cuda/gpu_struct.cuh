#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __global__
#define __global__
#endif
#ifndef __constant__
#define __constant__
#endif

#define GPU_CHECK(call)                                                   \
  do {                                                                    \
    cudaError_t error__ = (call);                                         \
    if (error__ != cudaSuccess) {                                         \
      std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                   cudaGetErrorString(error__));                          \
      std::abort();                                                       \
    }                                                                     \
  } while (0)

struct GPUBlockHandle {
  __host__ __device__ GPUBlockHandle() : offset_(0), size_(0) {}
  __host__ __device__ GPUBlockHandle(uint64_t off, uint64_t sz)
      : offset_(off), size_(sz) {}

  __host__ __device__ uint64_t offset() const { return offset_; }
  __host__ __device__ uint64_t size() const { return size_; }
  __host__ __device__ void set_offset(uint64_t off) { offset_ = off; }
  __host__ __device__ void set_size(uint64_t sz) { size_ = sz; }

  uint64_t offset_;
  uint64_t size_;
};

struct GPUInputFile {
  __host__ __device__ GPUInputFile()
      : level(0), file(nullptr), file_size(0), file_number(0) {}

  size_t level;
  char* file;
  size_t file_size;
  uint64_t file_number;
};

struct GPUFileMeta {
  uint64_t number = 0;
  uint64_t file_size = 0;
  size_t num_entries = 0;
};

struct GPUDecodedTables {
  GPUInputFile* input_files_d = nullptr;
  size_t num_inputs = 0;
  GPUBlockHandle* data_block_handles_d = nullptr;
  uint32_t* data_block_counts_d = nullptr;
  size_t num_data_blocks = 0;
  size_t total_num_kv = 0;
};

struct SSTableInfo {
  size_t num_data_block = 0;
  size_t num_restarts = 0;
  size_t total_num_kv = 0;
  size_t num_kv_last_data_block = 0;
};


#ifndef CHECK
#define CHECK GPU_CHECK
#endif
