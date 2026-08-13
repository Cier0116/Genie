#include "db/cuda/gpu_coding.cuh"

__host__ __device__ char* GPUEncodeVarint32(char* dst, uint32_t v) {
  auto* ptr = reinterpret_cast<unsigned char*>(dst);
  static const uint32_t B = 128;
  while (v >= B) {
    *(ptr++) = static_cast<unsigned char>((v & (B - 1)) | B);
    v >>= 7;
  }
  *(ptr++) = static_cast<unsigned char>(v);
  return reinterpret_cast<char*>(ptr);
}

__host__ __device__ char* GPUEncodeVarint64(char* dst, uint64_t v) {
  auto* ptr = reinterpret_cast<unsigned char*>(dst);
  static const uint64_t B = 128;
  while (v >= B) {
    *(ptr++) = static_cast<unsigned char>((v & (B - 1)) | B);
    v >>= 7;
  }
  *(ptr++) = static_cast<unsigned char>(v);
  return reinterpret_cast<char*>(ptr);
}

__host__ __device__ void GPUPutVarint32Varint32Varint32(char* dst, uint32_t v1,
                                                        uint32_t v2,
                                                        uint32_t v3,
                                                        size_t& encoded_size) {
  char buf[15];
  char* ptr = GPUEncodeVarint32(buf, v1);
  ptr = GPUEncodeVarint32(ptr, v2);
  ptr = GPUEncodeVarint32(ptr, v3);
  encoded_size = static_cast<size_t>(ptr - buf);
  memcpy(dst, buf, encoded_size);
}

__host__ __device__ void GPUPutFixed32(char* dst, uint32_t value) {
  memcpy(dst, &value, sizeof(value));
}

__host__ __device__ void GPUEncodeFixed32(char* dst, uint32_t value) {
  GPUPutFixed32(dst, value);
}

__host__ __device__ void GPUPutFixed64(char* dst, uint64_t value) {
  memcpy(dst, &value, sizeof(value));
}

__host__ __device__ void GPUPutFixed64Varint64(char* dst, uint64_t v1,
                                               uint64_t v2,
                                               size_t& encoded_size) {
  char buf[20];
  GPUPutFixed64(buf, v1);
  char* ptr = GPUEncodeVarint64(buf + sizeof(uint64_t), v2);
  encoded_size = static_cast<size_t>(ptr - buf);
  memcpy(dst, buf, encoded_size);
}

__host__ __device__ void GPUPutFixed64Fixed32(char* dst, uint64_t v1,
                                              uint32_t v2) {
  GPUPutFixed64(dst, v1);
  GPUPutFixed32(dst + sizeof(uint64_t), v2);
}

__host__ __device__ uint32_t GPUDecodeFixed32(const char* ptr) {
  uint32_t out;
  memcpy(&out, ptr, sizeof(out));
  return out;
}

__host__ __device__ uint64_t GPUDecodeFixed64(const char* ptr) {
  uint64_t out;
  memcpy(&out, ptr, sizeof(out));
  return out;
}

__host__ __device__ const char* GPUGetVarint32PtrFallback(const char* p,
                                                          const char* limit,
                                                          uint32_t* value) {
  uint32_t result = 0;
  for (uint32_t shift = 0; shift <= 28 && p < limit; shift += 7) {
    uint32_t byte = *(reinterpret_cast<const unsigned char*>(p));
    ++p;
    if (byte & 128) {
      result |= ((byte & 127) << shift);
    } else {
      result |= (byte << shift);
      *value = result;
      return p;
    }
  }
  return nullptr;
}

__host__ __device__ const char* GPUGetVarint32Ptr(const char* p,
                                                  const char* limit,
                                                  uint32_t* value) {
  if (p < limit) {
    uint32_t result = *(reinterpret_cast<const unsigned char*>(p));
    if ((result & 128) == 0) {
      *value = result;
      return p + 1;
    }
  }
  return GPUGetVarint32PtrFallback(p, limit, value);
}

__host__ __device__ const char* GPUGetVarint64Ptr(const char* p,
                                                  const char* limit,
                                                  uint64_t* value) {
  uint64_t result = 0;
  for (uint32_t shift = 0; shift <= 63 && p < limit; shift += 7) {
    uint64_t byte = *(reinterpret_cast<const unsigned char*>(p));
    ++p;
    if (byte & 128) {
      result |= ((byte & 127) << shift);
    } else {
      result |= (byte << shift);
      *value = result;
      return p;
    }
  }
  return nullptr;
}

