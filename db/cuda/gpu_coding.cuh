#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "db/cuda/gpu_struct.cuh"

__host__ __device__ char* GPUEncodeVarint32(char* dst, uint32_t v);
__host__ __device__ char* GPUEncodeVarint64(char* dst, uint64_t v);

__host__ __device__ void GPUPutVarint32Varint32Varint32(char* dst, uint32_t v1,
                                                        uint32_t v2,
                                                        uint32_t v3,
                                                        size_t& encoded_size);
__host__ __device__ void GPUPutFixed32(char* dst, uint32_t value);
__host__ __device__ void GPUEncodeFixed32(char* dst, uint32_t value);
__host__ __device__ void GPUPutFixed64(char* dst, uint64_t value);
__host__ __device__ void GPUPutFixed64Varint64(char* dst, uint64_t v1,
                                               uint64_t v2,
                                               size_t& encoded_size);
__host__ __device__ void GPUPutFixed64Fixed32(char* dst, uint64_t v1,
                                              uint32_t v2);

__host__ __device__ uint32_t GPUDecodeFixed32(const char* ptr);
__host__ __device__ uint64_t GPUDecodeFixed64(const char* ptr);

__host__ __device__ const char* GPUGetVarint32Ptr(const char* p,
                                                  const char* limit,
                                                  uint32_t* value);
__host__ __device__ const char* GPUGetVarint32PtrFallback(const char* p,
                                                          const char* limit,
                                                          uint32_t* value);
__host__ __device__ const char* GPUGetVarint64Ptr(const char* p,
                                                  const char* limit,
                                                  uint64_t* value);

