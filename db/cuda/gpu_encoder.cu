//
// Created by ubuntu on 7/6/24.
//

#include "gpu_encoder.cuh"

#include <chrono>
#include <cstring>
#include <mutex>

namespace {
inline uint32_t RestartCountForEntries(size_t num_entries) {
  if (num_entries == 0) return 1;
  return static_cast<uint32_t>((num_entries + BlockRestartInterval - 1) /
                               BlockRestartInterval);
}

uint64_t MonotonicMicros() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

struct GPUCompactionEncodePool {
  std::mutex mu;
  bool initialized = false;
  cudaStream_t streams[4]{};
  cudaEvent_t setup_done = nullptr;
  cudaEvent_t data_done[3]{};
  cudaEvent_t data_phase_done = nullptr;
  cudaEvent_t index_done[2]{};
  cudaEvent_t encode_done = nullptr;
  char* all_files_buffer_d = nullptr;
  size_t all_files_buffer_bytes = 0;
  char* index_keys_d = nullptr;
  size_t index_keys_bytes = 0;
  GPUBlockHandle* block_handles_d = nullptr;
  size_t block_handles_bytes = 0;
  uint32_t* restarts_for_index_d = nullptr;
  size_t restarts_for_index_bytes = 0;
  uint32_t* restarts_for_index_last_file_d = nullptr;
  size_t restarts_for_index_last_file_bytes = 0;
  uint32_t* restarts_d = nullptr;
  size_t restarts_bytes = 0;
  uint32_t* restarts_last_data_block_d = nullptr;
  size_t restarts_last_data_block_bytes = 0;

  ~GPUCompactionEncodePool() { Destroy(); }

  void Destroy() {
    if (all_files_buffer_d != nullptr) cudaFree(all_files_buffer_d);
    if (index_keys_d != nullptr) cudaFree(index_keys_d);
    if (block_handles_d != nullptr) cudaFree(block_handles_d);
    if (restarts_for_index_d != nullptr) cudaFree(restarts_for_index_d);
    if (restarts_for_index_last_file_d != nullptr) cudaFree(restarts_for_index_last_file_d);
    if (restarts_d != nullptr) cudaFree(restarts_d);
    if (restarts_last_data_block_d != nullptr) cudaFree(restarts_last_data_block_d);
    all_files_buffer_d = nullptr;
    index_keys_d = nullptr;
    block_handles_d = nullptr;
    restarts_for_index_d = nullptr;
    restarts_for_index_last_file_d = nullptr;
    restarts_d = nullptr;
    restarts_last_data_block_d = nullptr;
    all_files_buffer_bytes = 0;
    index_keys_bytes = 0;
    block_handles_bytes = 0;
    restarts_for_index_bytes = 0;
    restarts_for_index_last_file_bytes = 0;
    restarts_bytes = 0;
    restarts_last_data_block_bytes = 0;
    if (setup_done != nullptr) cudaEventDestroy(setup_done);
    if (data_phase_done != nullptr) cudaEventDestroy(data_phase_done);
    if (encode_done != nullptr) cudaEventDestroy(encode_done);
    setup_done = nullptr;
    data_phase_done = nullptr;
    encode_done = nullptr;
    for (auto& e : data_done) {
      if (e != nullptr) cudaEventDestroy(e);
      e = nullptr;
    }
    for (auto& e : index_done) {
      if (e != nullptr) cudaEventDestroy(e);
      e = nullptr;
    }
    for (auto& stream : streams) {
      if (stream != nullptr) cudaStreamDestroy(stream);
      stream = nullptr;
    }
    initialized = false;
  }

  void EnsureInitialized() {
    if (initialized) return;
    for (auto& stream : streams) {
      CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    }
    CHECK(cudaEventCreate(&setup_done));
    for (auto& e : data_done) CHECK(cudaEventCreate(&e));
    CHECK(cudaEventCreate(&data_phase_done));
    for (auto& e : index_done) CHECK(cudaEventCreate(&e));
    CHECK(cudaEventCreate(&encode_done));
    initialized = true;
  }

  template <typename T>
  void EnsureDeviceBuffer(T** buffer, size_t* capacity_bytes,
                          size_t required_bytes) {
    if (required_bytes == 0) required_bytes = sizeof(T);
    if (*buffer != nullptr && *capacity_bytes >= required_bytes) return;
    if (*buffer != nullptr) {
      CHECK(cudaFree(*buffer));
      *buffer = nullptr;
      *capacity_bytes = 0;
    }
    CHECK(cudaMalloc(reinterpret_cast<void**>(buffer), required_bytes));
    *capacity_bytes = required_bytes;
  }
};

GPUCompactionEncodePool& GetGPUCompactionEncodePool() {
  static GPUCompactionEncodePool pool;
  return pool;
}
}  // namespace


__host__ __device__ uint32_t GPUComputeBuiltinChecksumWithLastByte(
    const char* data, size_t data_size, char last_type) {
  uint32_t crc = GPUValue(data, data_size);
  crc = GPUExtend(crc, &last_type, 1);
  return GPUMask(crc);
}

__device__ void GPUPutBlockHandleFixed(char* dst, uint64_t offset, uint64_t size) {
  memset(dst, 0, encoded_index_entry);
  char* p = GPUEncodeVarint64(dst, offset);
  p = GPUEncodeVarint64(p, size);
  (void)p;
}

__device__ void BeginBuildDataBlock(
    uint32_t file_idx, uint32_t block_idx, char* current_block_buffer,
    GPUKeyValue* key_values_d, char* index_keys_d,
    size_t num_kv_current_data_block, uint32_t num_current_restarts,
    uint32_t* current_restarts, size_t size_current_data_block) {
  size_t shared = 0;
  size_t non_shared = keySize_ + 8;
  size_t encoded_size;

  for (size_t i = 0; i < num_kv_current_data_block; ++i) {
    GPUPutVarint32Varint32Varint32(
        current_block_buffer + key_value_size * i,
        static_cast<uint32_t>(shared), static_cast<uint32_t>(non_shared),
        static_cast<uint32_t>(valueSize_), encoded_size);

    memcpy(
        current_block_buffer + key_value_size * i + encoded_size,
        key_values_d[file_idx * num_kv_d + num_kv_data_block_d * block_idx + i]
            .key,
        non_shared);

    char* value =
        key_values_d[file_idx * num_kv_d + num_kv_data_block_d * block_idx + i]
            .value;

    memcpy(
        current_block_buffer + key_value_size * i + encoded_size + non_shared,
        value, valueSize_);
  }

  // 每个索引项中的key
  // num_data_block_d 指的是前面的文件的数据块数量
  memcpy(
      index_keys_d + (file_idx * num_data_block_d + block_idx) * (keySize_ + 8),
      key_values_d[file_idx * num_kv_d + num_kv_data_block_d * block_idx +
                   (num_kv_current_data_block - 1)]
          .key,
      keySize_ + 8);

  for (uint32_t i = 0; i < num_current_restarts; ++i) {
    GPUPutFixed32(current_block_buffer +
                      num_kv_current_data_block * key_value_size +
                      i * sizeof(uint32_t),
                  current_restarts[i]);
  }

  GPUPutFixed32(current_block_buffer +
                    num_kv_current_data_block * key_value_size +
                    num_current_restarts * sizeof(uint32_t),
                num_current_restarts);

  char trailer[5];
  char type = 0x0;
  trailer[0] = type;
  uint32_t checksum = GPUComputeBuiltinChecksumWithLastByte(
      current_block_buffer, size_current_data_block - 5, type);
  GPUEncodeFixed32(trailer + 1, checksum);

  memcpy(current_block_buffer + size_current_data_block - 5, trailer, 5);
}

__global__ void BuildDataBlocksKernel(char* buffer_d, GPUKeyValue* key_values_d,
                                      char* index_keys_d,
                                      uint32_t* restarts_d) {
  uint32_t file_idx = threadIdx.x;
  uint32_t block_idx = blockIdx.x;

  char* current_block_buffer = buffer_d + file_idx * size_file_d +
                               block_idx * size_complete_data_block_d;

  BeginBuildDataBlock(file_idx, block_idx, current_block_buffer, key_values_d,
                      index_keys_d, num_kv_data_block_d, num_restarts_d,
                      restarts_d, size_complete_data_block_d);
}

__global__ void BuildDataBlocksLastFileKernel(char* buffer_d,
                                              GPUKeyValue* key_values_d,
                                              char* index_keys_d,
                                              uint32_t* restarts_d) {
  uint32_t file_idx = num_outputs_d - 1;
  uint32_t block_idx = blockIdx.x;

  char* current_block_buffer = buffer_d + file_idx * size_file_d +
                               block_idx * size_complete_data_block_d;

  BeginBuildDataBlock(file_idx, block_idx, current_block_buffer, key_values_d,
                      index_keys_d, num_kv_data_block_d, num_restarts_d,
                      restarts_d, size_complete_data_block_d);
}

__global__ void BuildLastDataBlockLastFileKernel(
    char* buffer_d, GPUKeyValue* key_values_d, char* index_keys_d,
    size_t num_data_block_last_file, size_t num_kv_last_data_block_last_file,
    uint32_t num_restarts_last_data_block_last_file,
    uint32_t* restarts_last_data_block_last_file_d,
    size_t size_incomplete_data_block) {
  uint32_t file_idx = num_outputs_d - 1;
  uint32_t block_idx = num_data_block_last_file - 1;

  char* current_block_buffer = buffer_d + file_idx * size_file_d +
                               block_idx * size_complete_data_block_d;

  BeginBuildDataBlock(
      file_idx, block_idx, current_block_buffer, key_values_d, index_keys_d,
      num_kv_last_data_block_last_file, num_restarts_last_data_block_last_file,
      restarts_last_data_block_last_file_d, size_incomplete_data_block);
}

void BuildDataBlocks(char* buffer_d, GPUKeyValue* key_values_d,
                     char* index_keys_d, uint32_t* restarts_d,
                     size_t num_data_block, size_t num_outputs,
                     size_t num_kv_last_data_block,
                     size_t num_data_block_last_file,
                     uint32_t* restarts_last_data_block_d,
                     uint32_t num_restarts_last_data_block,
                     size_t size_incomplete_data_block, cudaStream_t* stream) {
  if (num_outputs > 1) {
    dim3 block(num_outputs - 1);
    dim3 grid(num_data_block);

    BuildDataBlocksKernel<<<grid, block, 0, stream[0]>>>(
        buffer_d, key_values_d, index_keys_d, restarts_d);
  }

  if (num_kv_last_data_block == 0) {
    dim3 block(1);
    dim3 grid(num_data_block_last_file);

    BuildDataBlocksLastFileKernel<<<grid, block, 0, stream[1]>>>(
        buffer_d, key_values_d, index_keys_d, restarts_d);
  } else {
    if (num_data_block_last_file > 1) {
      dim3 block(1);
      dim3 grid(num_data_block_last_file - 1);

      BuildDataBlocksLastFileKernel<<<grid, block, 0, stream[1]>>>(
          buffer_d, key_values_d, index_keys_d, restarts_d);
    }

    BuildLastDataBlockLastFileKernel<<<1, 1, 0, stream[2]>>>(
        buffer_d, key_values_d, index_keys_d, num_data_block_last_file,
        num_kv_last_data_block, num_restarts_last_data_block,
        restarts_last_data_block_d, size_incomplete_data_block);
  }
}

__device__ void BeginBuildDataBlockForCompaction(
    uint32_t file_idx, uint32_t block_idx, char* current_block_buffer,
    GPUKeyValue* key_values_d, char* index_keys_d,
    size_t num_kv_current_data_block, uint32_t num_current_restarts,
    uint32_t* current_restarts, size_t size_current_data_block) {
  size_t shared = 0;
  size_t non_shared = keySize_ + 8;
  size_t encoded_size;

  for (size_t i = 0; i < num_kv_current_data_block; ++i) {
    GPUPutVarint32Varint32Varint32(
        current_block_buffer + key_value_size * i,
        static_cast<uint32_t>(shared), static_cast<uint32_t>(non_shared),
        static_cast<uint32_t>(valueSize_), encoded_size);

    memcpy(current_block_buffer + key_value_size * i + encoded_size,
           key_values_d[file_idx * num_kv_compaction_d +
                        num_kv_data_block_compaction_d * block_idx + i]
               .key,
           non_shared);

    char* value = key_values_d[file_idx * num_kv_compaction_d +
                               num_kv_data_block_compaction_d * block_idx + i]
                      .value;
    memcpy(
        current_block_buffer + key_value_size * i + encoded_size + non_shared,
        value, valueSize_);
  }

  // 每个索引项中的key
  // num_data_block_d 指的是前面的文件的数据块数量
  memcpy(index_keys_d + (file_idx * num_data_block_compaction_d + block_idx) *
                            (keySize_ + 8),
         key_values_d[file_idx * num_kv_compaction_d +
                      num_kv_data_block_compaction_d * block_idx +
                      (num_kv_current_data_block - 1)]
             .key,
         keySize_ + 8);

  for (uint32_t i = 0; i < num_current_restarts; ++i) {
    GPUPutFixed32(current_block_buffer +
                      num_kv_current_data_block * key_value_size +
                      i * sizeof(uint32_t),
                  current_restarts[i]);
  }

  GPUPutFixed32(current_block_buffer +
                    num_kv_current_data_block * key_value_size +
                    num_current_restarts * sizeof(uint32_t),
                num_current_restarts);

  char trailer[5];
  char type = 0x0;
  trailer[0] = type;
  uint32_t checksum = GPUComputeBuiltinChecksumWithLastByte(
      current_block_buffer, size_current_data_block - 5, type);
  GPUEncodeFixed32(trailer + 1, checksum);

  memcpy(current_block_buffer + size_current_data_block - 5, trailer, 5);
}

__global__ void BuildDataBlocksKernelForCompaction(char* buffer_d,
                                                   GPUKeyValue* key_values_d,
                                                   char* index_keys_d,
                                                   uint32_t* restarts_d) {
  uint32_t file_idx = threadIdx.x;
  uint32_t block_idx = blockIdx.x;

  char* current_block_buffer =
      buffer_d + file_idx * size_file_compaction_d +
      block_idx * size_complete_data_block_compaction_d;

  BeginBuildDataBlockForCompaction(
      file_idx, block_idx, current_block_buffer, key_values_d, index_keys_d,
      num_kv_data_block_compaction_d, num_restarts_compaction_d, restarts_d,
      size_complete_data_block_compaction_d);
}

__global__ void BuildDataBlocksLastFileKernelForCompaction(
    char* buffer_d, GPUKeyValue* key_values_d, char* index_keys_d,
    uint32_t* restarts_d) {
  uint32_t file_idx = num_outputs_compaction_d - 1;
  uint32_t block_idx = blockIdx.x;

  char* current_block_buffer =
      buffer_d + file_idx * size_file_compaction_d +
      block_idx * size_complete_data_block_compaction_d;

  BeginBuildDataBlockForCompaction(
      file_idx, block_idx, current_block_buffer, key_values_d, index_keys_d,
      num_kv_data_block_compaction_d, num_restarts_compaction_d, restarts_d,
      size_complete_data_block_compaction_d);
}

__global__ void BuildLastDataBlockLastFileKernelForCompaction(
    char* buffer_d, GPUKeyValue* key_values_d, char* index_keys_d,
    size_t num_data_block_last_file, size_t num_kv_last_data_block_last_file,
    uint32_t num_restarts_last_data_block_last_file,
    uint32_t* restarts_last_data_block_last_file_d,
    size_t size_incomplete_data_block) {
  uint32_t file_idx = num_outputs_compaction_d - 1;
  uint32_t block_idx = num_data_block_last_file - 1;

  char* current_block_buffer =
      buffer_d + file_idx * size_file_compaction_d +
      block_idx * size_complete_data_block_compaction_d;

  BeginBuildDataBlockForCompaction(
      file_idx, block_idx, current_block_buffer, key_values_d, index_keys_d,
      num_kv_last_data_block_last_file, num_restarts_last_data_block_last_file,
      restarts_last_data_block_last_file_d, size_incomplete_data_block);
}

void BuildDataBlocksForCompaction(
    char* buffer_d, GPUKeyValue* key_values_d, char* index_keys_d,
    uint32_t* restarts_d, size_t num_data_block, size_t num_outputs,
    size_t num_kv_last_data_block, size_t num_data_block_last_file,
    uint32_t* restarts_last_data_block_d, uint32_t num_restarts_last_data_block,
    size_t size_incomplete_data_block, cudaStream_t* stream) {
  if (num_outputs > 1) {
    dim3 block(num_outputs - 1);
    dim3 grid(num_data_block);

    BuildDataBlocksKernelForCompaction<<<grid, block, 0, stream[0]>>>(
        buffer_d, key_values_d, index_keys_d, restarts_d);
  }

  if (num_kv_last_data_block == 0) {
    dim3 block(1);
    dim3 grid(num_data_block_last_file);

    BuildDataBlocksLastFileKernelForCompaction<<<grid, block, 0, stream[1]>>>(
        buffer_d, key_values_d, index_keys_d, restarts_d);
  } else {
    if (num_data_block_last_file > 1) {
      dim3 block(1);
      dim3 grid(num_data_block_last_file - 1);

      BuildDataBlocksLastFileKernelForCompaction<<<grid, block, 0, stream[1]>>>(
          buffer_d, key_values_d, index_keys_d, restarts_d);
    }

    BuildLastDataBlockLastFileKernelForCompaction<<<1, 1, 0, stream[2]>>>(
        buffer_d, key_values_d, index_keys_d, num_data_block_last_file,
        num_kv_last_data_block, num_restarts_last_data_block,
        restarts_last_data_block_d, size_incomplete_data_block);
  }
}

__global__ void ComputeDataBlockHandleKernel(GPUBlockHandle* block_handles_d,
                                             uint32_t* restarts_for_index_d) {
  uint32_t file_idx = threadIdx.x;
  uint32_t block_idx = blockIdx.x;

  block_handles_d[file_idx * num_data_block_d + block_idx].set_offset(
      block_idx * size_complete_data_block_d);
  block_handles_d[file_idx * num_data_block_d + block_idx].set_size(
      size_complete_data_block_d - 5);

  if (file_idx == 0)
    restarts_for_index_d[block_idx] = size_index_entry * block_idx;
}

__global__ void ComputeDataBlockHandleLastFileKernel(
    GPUBlockHandle* block_handles_d, uint32_t* restarts_for_index_last_file_d,
    size_t size_incomplete_data_block, size_t num_data_block_last_file) {
  uint32_t file_idx = num_outputs_d - 1;
  uint32_t block_idx = blockIdx.x;

  block_handles_d[file_idx * num_data_block_d + block_idx].set_offset(
      block_idx * size_complete_data_block_d);
  block_handles_d[file_idx * num_data_block_d + block_idx].set_size(
      size_complete_data_block_d - 5);

  restarts_for_index_last_file_d[block_idx] = size_index_entry * block_idx;

  if (block_idx == num_data_block_last_file - 1) {
    block_handles_d[file_idx * num_data_block_d + block_idx].set_size(
        size_incomplete_data_block - 5);
  }
}

__device__ void BeginBuildIndexBlock(uint32_t file_idx, uint32_t block_idx,
                                     char* current_index_buffer,
                                     char* index_keys_d,
                                     GPUBlockHandle* block_handles_d,
                                     uint32_t* current_restarts,
                                     size_t current_num_data_block) {
  size_t shared = 0;
  size_t non_shared = keySize_ + 8;
  size_t encoded_size;

  GPUPutVarint32Varint32Varint32(
      current_index_buffer + size_index_entry * block_idx,
      static_cast<uint32_t>(shared), static_cast<uint32_t>(non_shared),
      encoded_index_entry, encoded_size);

  memcpy(
      current_index_buffer + size_index_entry * block_idx + encoded_size,
      index_keys_d + (file_idx * num_data_block_d + block_idx) * (keySize_ + 8),
      keySize_ + 8);

  GPUPutBlockHandleFixed(
      current_index_buffer + size_index_entry * block_idx + encoded_size +
          keySize_ + 8,
      block_handles_d[file_idx * num_data_block_d + block_idx].offset(),
      block_handles_d[file_idx * num_data_block_d + block_idx].size());

  char* restarts_buffer = current_index_buffer +
                          size_index_entry * current_num_data_block +
                          block_idx * sizeof(uint32_t);

  GPUPutFixed32(restarts_buffer, current_restarts[block_idx]);
}

__global__ void BuildIndexBlockKernel(char* buffer_d, char* index_keys_d,
                                      GPUBlockHandle* block_handles_d,
                                      uint32_t* restarts_for_index_d) {
  uint32_t file_idx = threadIdx.x;
  uint32_t block_idx = blockIdx.x;

  char* current_index_buffer = buffer_d + file_idx * size_file_d + data_size_d;

  BeginBuildIndexBlock(file_idx, block_idx, current_index_buffer, index_keys_d,
                       block_handles_d, restarts_for_index_d, num_data_block_d);
}

__global__ void BuildIndexBlockLastFileKernel(
    char* buffer_d, char* index_keys_d, GPUBlockHandle* block_handles_d,
    uint32_t* restarts_for_index_last_file_d, size_t num_data_block_last_file,
    size_t data_size_last_file) {
  uint32_t file_idx = num_outputs_d - 1;
  uint32_t block_idx = blockIdx.x;

  char* current_index_buffer =
      buffer_d + file_idx * size_file_d + data_size_last_file;

  BeginBuildIndexBlock(file_idx, block_idx, current_index_buffer, index_keys_d,
                       block_handles_d, restarts_for_index_last_file_d,
                       num_data_block_last_file);
}

__global__ void ComputeChecksumKernel(char* buffer_d) {
  uint32_t file_idx = threadIdx.x;

  char* current_buffer =
      buffer_d + file_idx * size_file_d + data_size_d + index_size_d;

  GPUPutFixed32(current_buffer - 9, num_data_block_d);

  char trailer[5];
  char type = 0x0;
  trailer[0] = type;
  uint32_t checksum = GPUComputeBuiltinChecksumWithLastByte(
      current_buffer - index_size_d, index_size_d - 5, type);
  GPUEncodeFixed32(trailer + 1, checksum);

  memcpy(current_buffer - 5, trailer, 5);
}

__global__ void ComputeChecksumLastFileKernel(char* buffer_d,
                                              size_t num_data_block_last_file,
                                              size_t data_size_last_file,
                                              size_t index_size_last_file) {
  uint32_t file_idx = num_outputs_d - 1;

  char* current_buffer = buffer_d + file_idx * size_file_d +
                         data_size_last_file + index_size_last_file;

  GPUPutFixed32(current_buffer - 9, num_data_block_last_file);

  char trailer[5];
  char type = 0x0;
  trailer[0] = type;
  uint32_t checksum = GPUComputeBuiltinChecksumWithLastByte(
      current_buffer - index_size_last_file, index_size_last_file - 5, type);
  GPUEncodeFixed32(trailer + 1, checksum);

  memcpy(current_buffer - 5, trailer, 5);
}

void BuildIndexBlocks(char* buffer_d, char* index_keys_d,
                      GPUBlockHandle* block_handles_d, size_t num_outputs,
                      size_t num_data_block, uint32_t* restarts_for_index_d,
                      size_t num_data_block_last_file,
                      uint32_t* restarts_for_index_last_file_d,
                      size_t size_incomplete_data_block,
                      size_t data_size_last_file, size_t index_size_last_file,
                      cudaStream_t* stream) {
  if (num_outputs > 1) {
    dim3 block(num_outputs - 1);
    dim3 grid(num_data_block);

    ComputeDataBlockHandleKernel<<<grid, block, 0, stream[1]>>>(
        block_handles_d, restarts_for_index_d);

    // 第二个核函数需要第一个核函数的结果，它们使用同一个流，所以不需要进行同步
    BuildIndexBlockKernel<<<grid, block, 0, stream[1]>>>(
        buffer_d, index_keys_d, block_handles_d, restarts_for_index_d);

    ComputeChecksumKernel<<<1, block, 0, stream[1]>>>(buffer_d);
  }

  dim3 block(1);
  dim3 grid(num_data_block_last_file);

  ComputeDataBlockHandleLastFileKernel<<<grid, block, 0, stream[2]>>>(
      block_handles_d, restarts_for_index_last_file_d,
      size_incomplete_data_block, num_data_block_last_file);

  BuildIndexBlockLastFileKernel<<<grid, block, 0, stream[2]>>>(
      buffer_d, index_keys_d, block_handles_d, restarts_for_index_last_file_d,
      num_data_block_last_file, data_size_last_file);

  ComputeChecksumLastFileKernel<<<1, 1, 0, stream[2]>>>(
      buffer_d, num_data_block_last_file, data_size_last_file,
      index_size_last_file);
}

__global__ void ComputeDataBlockHandleKernelForCompaction(
    GPUBlockHandle* block_handles_d, uint32_t* restarts_for_index_d) {
  uint32_t file_idx = threadIdx.x;
  uint32_t block_idx = blockIdx.x;

  block_handles_d[file_idx * num_data_block_compaction_d + block_idx]
      .set_offset(block_idx * size_complete_data_block_compaction_d);
  block_handles_d[file_idx * num_data_block_compaction_d + block_idx].set_size(
      size_complete_data_block_compaction_d - 5);

  if (file_idx == 0)
    restarts_for_index_d[block_idx] = size_index_entry * block_idx;
}

__global__ void ComputeDataBlockHandleLastFileKernelForCompaction(
    GPUBlockHandle* block_handles_d, uint32_t* restarts_for_index_last_file_d,
    size_t size_incomplete_data_block, size_t num_data_block_last_file) {
  uint32_t file_idx = num_outputs_compaction_d - 1;
  uint32_t block_idx = blockIdx.x;

  block_handles_d[file_idx * num_data_block_compaction_d + block_idx]
      .set_offset(block_idx * size_complete_data_block_compaction_d);
  block_handles_d[file_idx * num_data_block_compaction_d + block_idx].set_size(
      size_complete_data_block_compaction_d - 5);

  restarts_for_index_last_file_d[block_idx] = size_index_entry * block_idx;

  if (block_idx == num_data_block_last_file - 1) {
    block_handles_d[file_idx * num_data_block_compaction_d + block_idx]
        .set_size(size_incomplete_data_block - 5);
  }
}

__device__ void BeginBuildIndexBlockForCompaction(
    uint32_t file_idx, uint32_t block_idx, char* current_index_buffer,
    char* index_keys_d, GPUBlockHandle* block_handles_d,
    uint32_t* current_restarts, size_t current_num_data_block) {
  size_t shared = 0;
  size_t non_shared = keySize_ + 8;
  size_t encoded_size;

  GPUPutVarint32Varint32Varint32(
      current_index_buffer + size_index_entry * block_idx,
      static_cast<uint32_t>(shared), static_cast<uint32_t>(non_shared),
      encoded_index_entry, encoded_size);

  memcpy(current_index_buffer + size_index_entry * block_idx + encoded_size,
         index_keys_d + (file_idx * num_data_block_compaction_d + block_idx) *
                            (keySize_ + 8),
         keySize_ + 8);

  GPUPutBlockHandleFixed(
      current_index_buffer + size_index_entry * block_idx + encoded_size +
          keySize_ + 8,
      block_handles_d[file_idx * num_data_block_compaction_d + block_idx]
          .offset(),
      block_handles_d[file_idx * num_data_block_compaction_d + block_idx]
          .size());

  char* restarts_buffer = current_index_buffer +
                          size_index_entry * current_num_data_block +
                          block_idx * sizeof(uint32_t);

  GPUPutFixed32(restarts_buffer, current_restarts[block_idx]);
}

__global__ void BuildIndexBlockKernelForCompaction(
    char* buffer_d, char* index_keys_d, GPUBlockHandle* block_handles_d,
    uint32_t* restarts_for_index_d) {
  uint32_t file_idx = threadIdx.x;
  uint32_t block_idx = blockIdx.x;

  char* current_index_buffer =
      buffer_d + file_idx * size_file_compaction_d + data_size_compaction_d;

  BeginBuildIndexBlockForCompaction(
      file_idx, block_idx, current_index_buffer, index_keys_d, block_handles_d,
      restarts_for_index_d, num_data_block_compaction_d);
}

__global__ void BuildIndexBlockLastFileKernelForCompaction(
    char* buffer_d, char* index_keys_d, GPUBlockHandle* block_handles_d,
    uint32_t* restarts_for_index_last_file_d, size_t num_data_block_last_file,
    size_t data_size_last_file) {
  uint32_t file_idx = num_outputs_compaction_d - 1;
  uint32_t block_idx = blockIdx.x;

  char* current_index_buffer =
      buffer_d + file_idx * size_file_compaction_d + data_size_last_file;

  BeginBuildIndexBlockForCompaction(
      file_idx, block_idx, current_index_buffer, index_keys_d, block_handles_d,
      restarts_for_index_last_file_d, num_data_block_last_file);
}

__global__ void ComputeChecksumKernelForCompaction(char* buffer_d) {
  uint32_t file_idx = threadIdx.x;

  char* current_buffer = buffer_d + file_idx * size_file_compaction_d +
                         data_size_compaction_d + index_size_compaction_d;

  GPUPutFixed32(current_buffer - 9, num_data_block_compaction_d);

  char trailer[5];
  char type = 0x0;
  trailer[0] = type;
  uint32_t checksum = GPUComputeBuiltinChecksumWithLastByte(
      current_buffer - index_size_compaction_d, index_size_compaction_d - 5,
      type);
  GPUEncodeFixed32(trailer + 1, checksum);

  memcpy(current_buffer - 5, trailer, 5);
}

__global__ void ComputeChecksumLastFileKernelForCompaction(
    char* buffer_d, size_t num_data_block_last_file, size_t data_size_last_file,
    size_t index_size_last_file) {
  uint32_t file_idx = num_outputs_compaction_d - 1;

  char* current_buffer = buffer_d + file_idx * size_file_compaction_d +
                         data_size_last_file + index_size_last_file;

  GPUPutFixed32(current_buffer - 9, num_data_block_last_file);

  char trailer[5];
  char type = 0x0;
  trailer[0] = type;
  uint32_t checksum = GPUComputeBuiltinChecksumWithLastByte(
      current_buffer - index_size_last_file, index_size_last_file - 5, type);
  GPUEncodeFixed32(trailer + 1, checksum);

  memcpy(current_buffer - 5, trailer, 5);
}

void BuildIndexBlocksForCompaction(
    char* buffer_d, char* index_keys_d, GPUBlockHandle* block_handles_d,
    size_t num_outputs, size_t num_data_block, uint32_t* restarts_for_index_d,
    size_t num_data_block_last_file, uint32_t* restarts_for_index_last_file_d,
    size_t size_incomplete_data_block, size_t data_size_last_file,
    size_t index_size_last_file, cudaStream_t* stream) {
  if (num_outputs > 1) {
    dim3 block(num_outputs - 1);
    dim3 grid(num_data_block);

    ComputeDataBlockHandleKernelForCompaction<<<grid, block, 0, stream[1]>>>(
        block_handles_d, restarts_for_index_d);

    // 第二个核函数需要第一个核函数的结果，它们使用同一个流，所以不需要进行同步
    BuildIndexBlockKernelForCompaction<<<grid, block, 0, stream[1]>>>(
        buffer_d, index_keys_d, block_handles_d, restarts_for_index_d);

    ComputeChecksumKernelForCompaction<<<1, block, 0, stream[1]>>>(buffer_d);
  }

  dim3 block(1);
  dim3 grid(num_data_block_last_file);

  ComputeDataBlockHandleLastFileKernelForCompaction<<<grid, block, 0,
                                                      stream[2]>>>(
      block_handles_d, restarts_for_index_last_file_d,
      size_incomplete_data_block, num_data_block_last_file);

  BuildIndexBlockLastFileKernelForCompaction<<<grid, block, 0, stream[2]>>>(
      buffer_d, index_keys_d, block_handles_d, restarts_for_index_last_file_d,
      num_data_block_last_file, data_size_last_file);

  ComputeChecksumLastFileKernelForCompaction<<<1, 1, 0, stream[2]>>>(
      buffer_d, num_data_block_last_file, data_size_last_file,
      index_size_last_file);

  CHECK(cudaStreamSynchronize(stream[2]));
}

namespace {

__device__ __forceinline__ uint32_t GPUSharedPrefixBytes(const char* a,
                                                         const char* b,
                                                         uint32_t n) {
  uint32_t shared = 0;
  while (shared < n && a[shared] == b[shared]) {
    ++shared;
  }
  return shared;
}

__global__ void ComputeSingleSSTableBlockPlansKernel(
    const GPUKeyValue* key_values_d, uint64_t total_num_kv,
    GPUFlushBlockPlan* block_plans_d, size_t num_blocks) {
  const unsigned int block_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (block_idx >= num_blocks) return;

  const uint64_t start = static_cast<uint64_t>(block_idx) * num_kv_data_block;
  if (start >= total_num_kv) return;

  const uint64_t remaining = total_num_kv - start;
  const uint32_t entry_count = static_cast<uint32_t>(
      remaining < static_cast<uint64_t>(num_kv_data_block)
          ? remaining
          : static_cast<uint64_t>(num_kv_data_block));
  GPUFlushBlockPlan plan{};
  plan.entry_count = entry_count;
  memcpy(plan.first_key, key_values_d[start].key, kGPUInternalKeySize);
  memcpy(plan.last_key, key_values_d[start + entry_count - 1].key,
         kGPUInternalKeySize);

  char prev_key[kGPUInternalKeySize];
  for (size_t i = 0; i < kGPUInternalKeySize; ++i) prev_key[i] = 0;

  uint32_t pos = 0;
  for (uint32_t i = 0; i < entry_count; ++i) {
    const bool restart = (i % BlockRestartInterval) == 0;
    const char* key = key_values_d[start + i].key;
    const uint32_t shared =
        restart ? 0 : GPUSharedPrefixBytes(prev_key, key, kGPUInternalKeySize);
    const uint32_t non_shared = kGPUInternalKeySize - shared;
    size_t encoded_size = 0;
    char tmp[15];
    GPUPutVarint32Varint32Varint32(tmp, shared, non_shared,
                                   static_cast<uint32_t>(valueSize_),
                                   encoded_size);
    pos += static_cast<uint32_t>(encoded_size) + non_shared +
           static_cast<uint32_t>(valueSize_);
    memcpy(prev_key, key, kGPUInternalKeySize);
  }

  const uint32_t restart_count =
      static_cast<uint32_t>((entry_count + BlockRestartInterval - 1) /
                            BlockRestartInterval);
  plan.raw_size = pos + restart_count * sizeof(uint32_t) + sizeof(uint32_t);
  block_plans_d[block_idx] = plan;
}

__global__ void ComputeSingleSSTableBlockOffsetsKernel(
    GPUFlushBlockPlan* block_plans_d, size_t num_blocks) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;

  uint64_t offset = 0;
  for (size_t i = 0; i < num_blocks; ++i) {
    block_plans_d[i].file_offset = offset;
    offset += static_cast<uint64_t>(block_plans_d[i].raw_size) + 5;
  }
}

__global__ void BuildSingleSSTableDataBlocksKernel(
    char* data_buffer_d, const GPUKeyValue* key_values_d,
    const GPUFlushBlockPlan* block_plans_d, size_t num_blocks) {
  const unsigned int block_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (block_idx >= num_blocks) return;

  const GPUFlushBlockPlan plan = block_plans_d[block_idx];
  const GPUKeyValue* block_kvs = key_values_d + block_idx * num_kv_data_block;
  char* dst = data_buffer_d + plan.file_offset;
  char prev_key[kGPUInternalKeySize];
  for (size_t i = 0; i < kGPUInternalKeySize; ++i) prev_key[i] = 0;

  uint32_t restart_offsets[8];
  uint32_t restart_count = 0;
  uint32_t pos = 0;

  for (uint32_t i = 0; i < plan.entry_count; ++i) {
    const bool restart = (i % BlockRestartInterval) == 0;
    if (restart) {
      restart_offsets[restart_count++] = pos;
    }

    const char* key = block_kvs[i].key;
    const uint32_t shared =
        restart ? 0 : GPUSharedPrefixBytes(prev_key, key, kGPUInternalKeySize);
    const uint32_t non_shared = kGPUInternalKeySize - shared;
    size_t encoded_size = 0;
    GPUPutVarint32Varint32Varint32(dst + pos, shared, non_shared,
                                   static_cast<uint32_t>(valueSize_),
                                   encoded_size);
    pos += static_cast<uint32_t>(encoded_size);
    memcpy(dst + pos, key + shared, non_shared);
    pos += non_shared;
    memcpy(dst + pos, block_kvs[i].value, valueSize_);
    pos += valueSize_;
    memcpy(prev_key, key, kGPUInternalKeySize);
  }

  for (uint32_t i = 0; i < restart_count; ++i) {
    GPUPutFixed32(dst + pos + i * sizeof(uint32_t), restart_offsets[i]);
  }
  pos += restart_count * sizeof(uint32_t);
  GPUPutFixed32(dst + pos, restart_count);

  char type = 0x0;
  uint32_t checksum =
      GPUComputeBuiltinChecksumWithLastByte(dst, plan.raw_size, type);
  dst[plan.raw_size] = type;
  GPUEncodeFixed32(dst + plan.raw_size + 1, checksum);
}

}  // namespace

void BuildSingleSSTableDataBlocksDevice(
    GPUKeyValue* key_value_d, uint64_t total_num_kv,
    std::vector<GPUFlushBlockPlan>* block_plans_host,
    char** data_buffer_d, size_t* total_data_bytes,
    GPUEncodePhaseTiming* phase_timing) {
  if (data_buffer_d == nullptr) return;
  *data_buffer_d = nullptr;
  if (total_data_bytes == nullptr || block_plans_host == nullptr ||
      key_value_d == nullptr || total_num_kv == 0) {
    return;
  }

  block_plans_host->clear();
  const size_t num_blocks =
      static_cast<size_t>((total_num_kv + num_kv_data_block - 1) /
                          num_kv_data_block);
  if (num_blocks == 0) {
    *total_data_bytes = 0;
    return;
  }

  cudaStream_t stream = nullptr;
  CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

  GPUFlushBlockPlan* block_plans_d = nullptr;
  const uint64_t setup_start = MonotonicMicros();
  CHECK(cudaMalloc(reinterpret_cast<void**>(&block_plans_d),
                   num_blocks * sizeof(GPUFlushBlockPlan)));
  if (phase_timing != nullptr) {
    phase_timing->setup_micros = MonotonicMicros() - setup_start;
    phase_timing->wait_for_pool_micros = 0;
    phase_timing->index_blocks_micros = 0;
    phase_timing->snapshot_micros = 0;
  }

  const uint64_t plan_start = MonotonicMicros();
  const int threads = 256;
  const int blocks = static_cast<int>((num_blocks + threads - 1) / threads);
  ComputeSingleSSTableBlockPlansKernel<<<blocks, threads, 0, stream>>>(
      key_value_d, total_num_kv, block_plans_d, num_blocks);
  CHECK(cudaGetLastError());
  ComputeSingleSSTableBlockOffsetsKernel<<<1, 1, 0, stream>>>(block_plans_d,
                                                              num_blocks);
  CHECK(cudaGetLastError());
  CHECK(cudaStreamSynchronize(stream));
  if (phase_timing != nullptr) {
    phase_timing->plan_micros = MonotonicMicros() - plan_start;
  }

  block_plans_host->resize(num_blocks);
  const uint64_t copy_start = MonotonicMicros();
  CHECK(cudaMemcpyAsync(block_plans_host->data(), block_plans_d,
                        num_blocks * sizeof(GPUFlushBlockPlan),
                        cudaMemcpyDeviceToHost, stream));
  CHECK(cudaStreamSynchronize(stream));
  if (phase_timing != nullptr) {
    phase_timing->plan_copy_micros = MonotonicMicros() - copy_start;
  }

  const GPUFlushBlockPlan& last = block_plans_host->back();
  const size_t bytes = static_cast<size_t>(last.file_offset) +
                       static_cast<size_t>(last.raw_size) + 5;
  *total_data_bytes = bytes;

  CHECK(cudaMalloc(reinterpret_cast<void**>(data_buffer_d), bytes));

  const uint64_t encode_start = MonotonicMicros();
  BuildSingleSSTableDataBlocksKernel<<<blocks, threads, 0, stream>>>(
      *data_buffer_d, key_value_d, block_plans_d, num_blocks);
  CHECK(cudaGetLastError());
  CHECK(cudaStreamSynchronize(stream));
  if (phase_timing != nullptr) {
    phase_timing->data_blocks_micros = MonotonicMicros() - encode_start;
  }

  cudaFree(block_plans_d);
  cudaStreamDestroy(stream);
}

void BuildSSTables(GPUKeyValue* key_value_d, std::vector<SSTableInfo>& infos,
                   char** all_files_buffer, size_t& estimate_file_size,
                   size_t& data_size, size_t& index_size,
                   size_t& data_size_last_file, size_t& index_size_last_file,
                   uint32_t& num_restarts,
                   uint32_t& num_restarts_last_data_block) {
  size_t num_outputs = infos.size();

  cudaStream_t stream[4];
  for (auto& s : stream) {
    cudaStreamCreate(&s);
  }

  num_restarts = static_cast<uint32_t>(infos[0].num_restarts);  // 完整数据块的restarts数量

  // 最后一个数据块的restarts数量
  num_restarts_last_data_block =
      static_cast<uint32_t>(infos[num_outputs - 1].num_restarts);
  // 最后一个文件的数据块数量
  size_t num_data_block_last_file = infos[num_outputs - 1].num_data_block;
  // 最后一个数据块的KV对数量
  size_t num_kv_last_data_block = infos[num_outputs - 1].num_kv_last_data_block;

  // 完整数据块大小
  size_t size_complete_data_block = key_value_size * num_kv_data_block +
                                    (num_restarts + 1) * sizeof(uint32_t) + 5;

  // 非完整数据块大小
  size_t size_incomplete_data_block;
  if (num_kv_last_data_block == 0) {
    size_incomplete_data_block = size_complete_data_block;
  } else {
    size_incomplete_data_block =
        key_value_size * num_kv_last_data_block +
        (num_restarts_last_data_block + 1) * sizeof(uint32_t) + 5;
  }

  // 数据块大小
  // 数据总数量 * size_complete_data_block + size_incomplete_data_block

  // 索引块大小
  // 数据块数量 * (size_index_entry + sizeof(uint32_t)) + sizeof(uint32_t) + 5

  // 一个SSTable大小的估计值
  // data_size + index_size + 2048 - (data_size + index_size) % 2048

  size_t num_kv, num_data_block = 0;
  if (num_outputs > 1) {
    num_kv = infos[0].total_num_kv;
    num_data_block = infos[0].num_data_block;
    data_size = num_data_block * size_complete_data_block;
    index_size = num_data_block * (size_index_entry + sizeof(uint32_t)) +
                 sizeof(uint32_t) + 5;

    estimate_file_size =
        data_size + index_size + 1024 - (data_size + index_size) % 1024;
  }

  data_size_last_file =
      (num_data_block_last_file - 1) * size_complete_data_block +
      size_incomplete_data_block;
  index_size_last_file =
      num_data_block_last_file * (size_index_entry + sizeof(uint32_t)) +
      sizeof(uint32_t) + 5;

  size_t estimate_last_file_size =
      data_size_last_file + index_size_last_file + 1024 -
      (data_size_last_file + index_size_last_file) % 1024;

  // 编码后所有SSTable的大小的估计值
  size_t total_estimate_file_size =
      (num_outputs - 1) * estimate_file_size + estimate_last_file_size;
  // index_keys 用
  size_t total_num_all_data_blocks =
      (num_outputs - 1) * num_data_block + num_data_block_last_file;

  // 申请主机内存
  // 数据块的restarts
  auto* restarts = new uint32_t[num_restarts];
  for (uint32_t i = 0; i < num_restarts; ++i) {
    restarts[i] = BlockRestartInterval * key_value_size * i;
  }

  // 最后一个文件的最后一个数据块的restarts信息
  auto* restarts_last_data_block = new uint32_t[num_restarts_last_data_block];
  for (uint32_t i = 0; i < num_restarts_last_data_block; ++i) {
    restarts_last_data_block[i] = BlockRestartInterval * key_value_size * i;
  }

  *all_files_buffer = new char[total_estimate_file_size];

  // 申请设备内存
  // 数据块
  char* all_files_buffer_d;
  char* index_keys_d;

  // 索引块
  GPUBlockHandle* block_handles_d;
  uint32_t* restarts_for_index_d;
  uint32_t* restarts_for_index_last_file_d;

  // 数据块的重启点
  uint32_t* restarts_d;
  uint32_t* restarts_last_data_block_d;

  cudaMallocAsync(&all_files_buffer_d, total_estimate_file_size, stream[0]);
  cudaMallocAsync(&index_keys_d, total_num_all_data_blocks * (keySize_ + 8),
                  stream[1]);
  cudaMallocAsync(&block_handles_d,
                  total_num_all_data_blocks * sizeof(GPUBlockHandle),
                  stream[2]);
  cudaMallocAsync(&restarts_for_index_d, (num_data_block > 0 ? num_data_block : 1) * sizeof(uint32_t),
                  stream[3]);
  cudaMallocAsync(&restarts_d, num_restarts * sizeof(uint32_t), stream[0]);
  cudaMallocAsync(&restarts_last_data_block_d,
                  num_restarts_last_data_block * sizeof(uint32_t), stream[1]);
  cudaMallocAsync(&restarts_for_index_last_file_d,
                  num_data_block_last_file * sizeof(uint32_t), stream[2]);

  // 数据传输
  // 常量内存
  cudaMemcpyToSymbolAsync(num_data_block_d, &num_data_block, sizeof(size_t), 0,
                          cudaMemcpyHostToDevice, stream[1]);
  cudaMemcpyToSymbolAsync(num_restarts_d, &num_restarts, sizeof(uint32_t), 0,
                          cudaMemcpyHostToDevice, stream[2]);
  cudaMemcpyToSymbolAsync(size_complete_data_block_d, &size_complete_data_block,
                          sizeof(size_t), 0, cudaMemcpyHostToDevice, stream[3]);
  cudaMemcpyToSymbolAsync(num_kv_d, &num_kv, sizeof(size_t), 0,
                          cudaMemcpyHostToDevice, stream[0]);
  cudaMemcpyToSymbolAsync(size_file_d, &estimate_file_size, sizeof(size_t), 0,
                          cudaMemcpyHostToDevice, stream[1]);
  cudaMemcpyToSymbolAsync(num_outputs_d, &num_outputs, sizeof(size_t), 0,
                          cudaMemcpyHostToDevice, stream[2]);
  cudaMemcpyToSymbolAsync(data_size_d, &data_size, sizeof(size_t), 0,
                          cudaMemcpyHostToDevice, stream[3]);
  cudaMemcpyToSymbolAsync(index_size_d, &index_size, sizeof(size_t), 0,
                          cudaMemcpyHostToDevice, stream[0]);
  cudaMemcpyToSymbolAsync(num_kv_data_block_d, &num_kv_data_block,
                          sizeof(size_t), 0, cudaMemcpyHostToDevice, stream[1]);

  // 全局内存
  auto start_time = std::chrono::high_resolution_clock::now();
  cudaMemcpyAsync(restarts_d, restarts, num_restarts * sizeof(uint32_t),
                  cudaMemcpyHostToDevice, stream[2]);
  cudaMemcpyAsync(restarts_last_data_block_d, restarts_last_data_block,
                  num_restarts_last_data_block * sizeof(uint32_t),
                  cudaMemcpyHostToDevice, stream[3]);
  auto end_time = std::chrono::high_resolution_clock::now();
  auto duration = std::chrono::duration_cast<std::chrono::microseconds>(
      end_time - start_time);

  for (auto& s : stream) {
    CHECK(cudaStreamSynchronize(s));
  }

  BuildDataBlocks(all_files_buffer_d, key_value_d, index_keys_d, restarts_d,
                  num_data_block, num_outputs, num_kv_last_data_block,
                  num_data_block_last_file, restarts_last_data_block_d,
                  num_restarts_last_data_block, size_incomplete_data_block,
                  stream);

  BuildIndexBlocks(all_files_buffer_d, index_keys_d, block_handles_d,
                   num_outputs, num_data_block, restarts_for_index_d,
                   num_data_block_last_file, restarts_for_index_last_file_d,
                   size_incomplete_data_block, data_size_last_file,
                   index_size_last_file, stream);

  for (auto& s : stream) {
    CHECK(cudaStreamSynchronize(s));
  }

  start_time = std::chrono::high_resolution_clock::now();
  cudaMemcpy(*all_files_buffer, all_files_buffer_d, total_estimate_file_size,
             cudaMemcpyDeviceToHost);
  end_time = std::chrono::high_resolution_clock::now();
  duration = std::chrono::duration_cast<std::chrono::microseconds>(
      end_time - start_time);

  // 释放资源
  cudaFree(all_files_buffer_d);
  cudaFree(index_keys_d);
  cudaFree(restarts_last_data_block_d);
  cudaFree(block_handles_d);
  cudaFree(restarts_for_index_d);
  cudaFree(restarts_for_index_last_file_d);
  cudaFree(restarts_d);

  for (auto& s : stream) {
    cudaStreamDestroy(s);
  }

  delete[] restarts;
  delete[] restarts_last_data_block;
}

void BuildSSTablesForCompaction(GPUKeyValue* key_value_d,
                                std::vector<SSTableInfo>& infos,
                                char** all_files_buffer,
                                size_t& estimate_file_size, size_t& data_size,
                                size_t& index_size, size_t& data_size_last_file,
                                size_t& index_size_last_file,
                                uint32_t& num_restarts,
                                uint32_t& num_restarts_last_data_block) {
  size_t num_outputs = infos.size();

  cudaStream_t stream[4];
  for (auto& s : stream) {
    cudaStreamCreate(&s);
  }

  num_restarts = static_cast<uint32_t>(infos[0].num_restarts);  // 完整数据块的restarts数量

  // 最后一个数据块的restarts数量
  num_restarts_last_data_block =
      static_cast<uint32_t>(infos[num_outputs - 1].num_restarts);
  // 最后一个文件的数据块数量
  size_t num_data_block_last_file = infos[num_outputs - 1].num_data_block;
  // 最后一个数据块的KV对数量
  size_t num_kv_last_data_block = infos[num_outputs - 1].num_kv_last_data_block;

  // 完整数据块大小
  size_t size_complete_data_block = key_value_size * num_kv_data_block +
                                    (num_restarts + 1) * sizeof(uint32_t) + 5;

  // 非完整数据块大小
  size_t size_incomplete_data_block;
  if (num_kv_last_data_block == 0) {
    size_incomplete_data_block = size_complete_data_block;
  } else {
    size_incomplete_data_block =
        key_value_size * num_kv_last_data_block +
        (num_restarts_last_data_block + 1) * sizeof(uint32_t) + 5;
  }

  // 数据块大小
  // 数据总数量 * size_complete_data_block + size_incomplete_data_block

  // 索引块大小
  // 数据块数量 * (size_index_entry + sizeof(uint32_t)) + sizeof(uint32_t) + 5

  // 一个SSTable大小的估计值
  // data_size + index_size + 2048 - (data_size + index_size) % 2048

  size_t num_kv = 0, num_data_block = 0;
  if (num_outputs > 1) {
    num_kv = infos[0].total_num_kv;
    num_data_block = infos[0].num_data_block;
    data_size = num_data_block * size_complete_data_block;
    index_size = num_data_block * (size_index_entry + sizeof(uint32_t)) +
                 sizeof(uint32_t) + 5;

    estimate_file_size =
        data_size + index_size + 1024 - (data_size + index_size) % 1024;
  }

  data_size_last_file =
      (num_data_block_last_file - 1) * size_complete_data_block +
      size_incomplete_data_block;
  index_size_last_file =
      num_data_block_last_file * (size_index_entry + sizeof(uint32_t)) +
      sizeof(uint32_t) + 5;

  size_t estimate_last_file_size =
      data_size_last_file + index_size_last_file + 1024 -
      (data_size_last_file + index_size_last_file) % 1024;

  // 编码后所有SSTable的大小的估计值
  size_t total_estimate_file_size =
      (num_outputs - 1) * estimate_file_size + estimate_last_file_size;
  // index_keys 用
  size_t total_num_all_data_blocks =
      (num_outputs - 1) * num_data_block + num_data_block_last_file;

  // 申请主机内存
  // 数据块的restarts
  auto* restarts = new uint32_t[num_restarts];
  for (uint32_t i = 0; i < num_restarts; ++i) {
    restarts[i] = BlockRestartInterval * key_value_size * i;
  }

  // 最后一个文件的最后一个数据块的restarts信息
  auto* restarts_last_data_block = new uint32_t[num_restarts_last_data_block];
  for (uint32_t i = 0; i < num_restarts_last_data_block; ++i) {
    restarts_last_data_block[i] = BlockRestartInterval * key_value_size * i;
  }

  *all_files_buffer = new char[total_estimate_file_size];

  // 申请设备内存
  // 数据块
  char* all_files_buffer_d;
  char* index_keys_d;

  // 索引块
  GPUBlockHandle* block_handles_d;
  uint32_t* restarts_for_index_d;
  uint32_t* restarts_for_index_last_file_d;

  // 数据块的重启点
  uint32_t* restarts_d;
  uint32_t* restarts_last_data_block_d;

  cudaMallocAsync(&all_files_buffer_d, total_estimate_file_size, stream[0]);
  cudaMallocAsync(&index_keys_d, total_num_all_data_blocks * (keySize_ + 8),
                  stream[1]);
  cudaMallocAsync(&block_handles_d,
                  total_num_all_data_blocks * sizeof(GPUBlockHandle),
                  stream[2]);
  cudaMallocAsync(&restarts_for_index_d, (num_data_block > 0 ? num_data_block : 1) * sizeof(uint32_t),
                  stream[3]);
  cudaMallocAsync(&restarts_d, num_restarts * sizeof(uint32_t), stream[0]);
  cudaMallocAsync(&restarts_last_data_block_d,
                  num_restarts_last_data_block * sizeof(uint32_t), stream[1]);
  cudaMallocAsync(&restarts_for_index_last_file_d,
                  num_data_block_last_file * sizeof(uint32_t), stream[2]);

  // 数据传输
  // 常量内存
  cudaMemcpyToSymbolAsync(num_data_block_compaction_d, &num_data_block,
                          sizeof(size_t), 0, cudaMemcpyHostToDevice, stream[1]);
  cudaMemcpyToSymbolAsync(num_restarts_compaction_d, &num_restarts,
                          sizeof(uint32_t), 0, cudaMemcpyHostToDevice,
                          stream[2]);
  cudaMemcpyToSymbolAsync(size_complete_data_block_compaction_d,
                          &size_complete_data_block, sizeof(size_t), 0,
                          cudaMemcpyHostToDevice, stream[3]);
  cudaMemcpyToSymbolAsync(num_kv_compaction_d, &num_kv, sizeof(size_t), 0,
                          cudaMemcpyHostToDevice, stream[0]);
  cudaMemcpyToSymbolAsync(size_file_compaction_d, &estimate_file_size,
                          sizeof(size_t), 0, cudaMemcpyHostToDevice, stream[1]);
  cudaMemcpyToSymbolAsync(num_outputs_compaction_d, &num_outputs,
                          sizeof(size_t), 0, cudaMemcpyHostToDevice, stream[2]);
  cudaMemcpyToSymbolAsync(data_size_compaction_d, &data_size, sizeof(size_t), 0,
                          cudaMemcpyHostToDevice, stream[3]);
  cudaMemcpyToSymbolAsync(index_size_compaction_d, &index_size, sizeof(size_t),
                          0, cudaMemcpyHostToDevice, stream[0]);
  cudaMemcpyToSymbolAsync(num_kv_data_block_compaction_d, &num_kv_data_block,
                          sizeof(size_t), 0, cudaMemcpyHostToDevice, stream[1]);

  // 全局内存
  cudaMemcpyAsync(restarts_d, restarts, num_restarts * sizeof(uint32_t),
                  cudaMemcpyHostToDevice, stream[2]);
  cudaMemcpyAsync(restarts_last_data_block_d, restarts_last_data_block,
                  num_restarts_last_data_block * sizeof(uint32_t),
                  cudaMemcpyHostToDevice, stream[3]);

  for (auto& s : stream) {
    CHECK(cudaStreamSynchronize(s));
  }

  BuildDataBlocksForCompaction(
      all_files_buffer_d, key_value_d, index_keys_d, restarts_d, num_data_block,
      num_outputs, num_kv_last_data_block, num_data_block_last_file,
      restarts_last_data_block_d, num_restarts_last_data_block,
      size_incomplete_data_block, stream);

  BuildIndexBlocksForCompaction(
      all_files_buffer_d, index_keys_d, block_handles_d, num_outputs,
      num_data_block, restarts_for_index_d, num_data_block_last_file,
      restarts_for_index_last_file_d, size_incomplete_data_block,
      data_size_last_file, index_size_last_file, stream);

  cudaMemcpy(*all_files_buffer, all_files_buffer_d, total_estimate_file_size,
             cudaMemcpyDeviceToHost);

  // 释放资源
  cudaFree(all_files_buffer_d);
  cudaFree(index_keys_d);
  cudaFree(restarts_last_data_block_d);
  cudaFree(block_handles_d);
  cudaFree(restarts_for_index_d);
  cudaFree(restarts_for_index_last_file_d);
  cudaFree(restarts_d);

  for (auto& s : stream) {
    cudaStreamDestroy(s);
  }

  delete[] restarts;
  delete[] restarts_last_data_block;
}

void BuildSSTablesForCompactionDevice(
    GPUKeyValue* key_value_d, std::vector<SSTableInfo>& infos,
    char** all_files_buffer_d, size_t& estimate_file_size, size_t& data_size,
    size_t& index_size, size_t& data_size_last_file,
    size_t& index_size_last_file, uint32_t& num_restarts,
    uint32_t& num_restarts_last_data_block,
    GPUEncodePhaseTiming* phase_timing) {
  const size_t num_outputs = infos.size();
  if (all_files_buffer_d == nullptr) return;
  *all_files_buffer_d = nullptr;
  if (num_outputs == 0) return;

  auto& pool = GetGPUCompactionEncodePool();
  const uint64_t wait_start = MonotonicMicros();
  std::lock_guard<std::mutex> guard(pool.mu);
  if (phase_timing != nullptr) {
    phase_timing->wait_for_pool_micros = MonotonicMicros() - wait_start;
  }
  pool.EnsureInitialized();
  cudaStream_t* stream = pool.streams;

  num_restarts = static_cast<uint32_t>(infos[0].num_restarts);
  num_restarts_last_data_block =
      static_cast<uint32_t>(infos[num_outputs - 1].num_restarts);
  size_t num_data_block_last_file = infos[num_outputs - 1].num_data_block;
  size_t num_kv_last_data_block = infos[num_outputs - 1].num_kv_last_data_block;

  const size_t size_complete_data_block =
      key_value_size * num_kv_data_block +
      (num_restarts + 1) * sizeof(uint32_t) + 5;

  size_t size_incomplete_data_block = size_complete_data_block;
  if (num_kv_last_data_block != 0) {
    size_incomplete_data_block =
        key_value_size * num_kv_last_data_block +
        (num_restarts_last_data_block + 1) * sizeof(uint32_t) + 5;
  }

  size_t num_kv = 0, num_data_block = 0;
  if (num_outputs > 1) {
    num_kv = infos[0].total_num_kv;
    num_data_block = infos[0].num_data_block;
    data_size = num_data_block * size_complete_data_block;
    index_size = num_data_block * (size_index_entry + sizeof(uint32_t)) +
                 sizeof(uint32_t) + 5;
    estimate_file_size =
        data_size + index_size + 1024 - (data_size + index_size) % 1024;
  } else {
    estimate_file_size = 0;
    data_size = 0;
    index_size = 0;
  }

  data_size_last_file =
      (num_data_block_last_file - 1) * size_complete_data_block +
      size_incomplete_data_block;
  index_size_last_file =
      num_data_block_last_file * (size_index_entry + sizeof(uint32_t)) +
      sizeof(uint32_t) + 5;

  const size_t estimate_last_file_size =
      data_size_last_file + index_size_last_file + 1024 -
      (data_size_last_file + index_size_last_file) % 1024;
  const size_t total_estimate_file_size =
      (num_outputs - 1) * estimate_file_size + estimate_last_file_size;
  const size_t total_num_all_data_blocks =
      (num_outputs - 1) * num_data_block + num_data_block_last_file;

  auto* restarts = new uint32_t[num_restarts];
  for (uint32_t i = 0; i < num_restarts; ++i) {
    restarts[i] = BlockRestartInterval * key_value_size * i;
  }
  auto* restarts_last_data_block = new uint32_t[num_restarts_last_data_block];
  for (uint32_t i = 0; i < num_restarts_last_data_block; ++i) {
    restarts_last_data_block[i] = BlockRestartInterval * key_value_size * i;
  }

  const uint64_t setup_start = MonotonicMicros();
  pool.EnsureDeviceBuffer(&pool.all_files_buffer_d, &pool.all_files_buffer_bytes,
                          total_estimate_file_size);
  pool.EnsureDeviceBuffer(&pool.index_keys_d, &pool.index_keys_bytes,
                          total_num_all_data_blocks * (keySize_ + 8));
  pool.EnsureDeviceBuffer(&pool.block_handles_d, &pool.block_handles_bytes,
                          total_num_all_data_blocks * sizeof(GPUBlockHandle));
  pool.EnsureDeviceBuffer(&pool.restarts_for_index_d,
                          &pool.restarts_for_index_bytes,
                          (num_data_block > 0 ? num_data_block : 1) *
                              sizeof(uint32_t));
  pool.EnsureDeviceBuffer(&pool.restarts_for_index_last_file_d,
                          &pool.restarts_for_index_last_file_bytes,
                          num_data_block_last_file * sizeof(uint32_t));
  pool.EnsureDeviceBuffer(&pool.restarts_d, &pool.restarts_bytes,
                          num_restarts * sizeof(uint32_t));
  pool.EnsureDeviceBuffer(&pool.restarts_last_data_block_d,
                          &pool.restarts_last_data_block_bytes,
                          num_restarts_last_data_block * sizeof(uint32_t));

  cudaMemcpyToSymbolAsync(num_data_block_compaction_d, &num_data_block,
                          sizeof(size_t), 0, cudaMemcpyHostToDevice, stream[3]);
  cudaMemcpyToSymbolAsync(num_restarts_compaction_d, &num_restarts,
                          sizeof(uint32_t), 0, cudaMemcpyHostToDevice, stream[3]);
  cudaMemcpyToSymbolAsync(size_complete_data_block_compaction_d,
                          &size_complete_data_block, sizeof(size_t), 0,
                          cudaMemcpyHostToDevice, stream[3]);
  cudaMemcpyToSymbolAsync(num_kv_compaction_d, &num_kv, sizeof(size_t), 0,
                          cudaMemcpyHostToDevice, stream[3]);
  cudaMemcpyToSymbolAsync(size_file_compaction_d, &estimate_file_size,
                          sizeof(size_t), 0, cudaMemcpyHostToDevice, stream[3]);
  cudaMemcpyToSymbolAsync(num_outputs_compaction_d, &num_outputs,
                          sizeof(size_t), 0, cudaMemcpyHostToDevice, stream[3]);
  cudaMemcpyToSymbolAsync(data_size_compaction_d, &data_size, sizeof(size_t), 0,
                          cudaMemcpyHostToDevice, stream[3]);
  cudaMemcpyToSymbolAsync(index_size_compaction_d, &index_size, sizeof(size_t),
                          0, cudaMemcpyHostToDevice, stream[3]);
  cudaMemcpyToSymbolAsync(num_kv_data_block_compaction_d, &num_kv_data_block,
                          sizeof(size_t), 0, cudaMemcpyHostToDevice, stream[3]);
  cudaMemcpyAsync(pool.restarts_d, restarts, num_restarts * sizeof(uint32_t),
                  cudaMemcpyHostToDevice, stream[3]);
  cudaMemcpyAsync(pool.restarts_last_data_block_d, restarts_last_data_block,
                  num_restarts_last_data_block * sizeof(uint32_t),
                  cudaMemcpyHostToDevice, stream[3]);
  CHECK(cudaEventRecord(pool.setup_done, stream[3]));
  CHECK(cudaEventSynchronize(pool.setup_done));
  if (phase_timing != nullptr) {
    phase_timing->setup_micros = MonotonicMicros() - setup_start;
  }

  for (int i = 0; i < 3; ++i) {
    CHECK(cudaStreamWaitEvent(stream[i], pool.setup_done, 0));
  }
  BuildDataBlocksForCompaction(pool.all_files_buffer_d, key_value_d,
                               pool.index_keys_d, pool.restarts_d,
                               num_data_block, num_outputs,
                               num_kv_last_data_block,
                               num_data_block_last_file,
                               pool.restarts_last_data_block_d,
                               num_restarts_last_data_block,
                               size_incomplete_data_block, stream);
  for (int i = 0; i < 3; ++i) {
    CHECK(cudaEventRecord(pool.data_done[i], stream[i]));
    CHECK(cudaStreamWaitEvent(stream[3], pool.data_done[i], 0));
  }
  CHECK(cudaEventRecord(pool.data_phase_done, stream[3]));

  for (int dep = 0; dep < 3; ++dep) {
    CHECK(cudaStreamWaitEvent(stream[1], pool.data_done[dep], 0));
    CHECK(cudaStreamWaitEvent(stream[2], pool.data_done[dep], 0));
  }
  BuildIndexBlocksForCompaction(pool.all_files_buffer_d, pool.index_keys_d,
                                pool.block_handles_d, num_outputs,
                                num_data_block, pool.restarts_for_index_d,
                                num_data_block_last_file,
                                pool.restarts_for_index_last_file_d,
                                size_incomplete_data_block,
                                data_size_last_file, index_size_last_file,
                                stream);
  CHECK(cudaEventRecord(pool.index_done[0], stream[1]));
  CHECK(cudaEventRecord(pool.index_done[1], stream[2]));
  CHECK(cudaStreamWaitEvent(stream[3], pool.index_done[0], 0));
  CHECK(cudaStreamWaitEvent(stream[3], pool.index_done[1], 0));
  CHECK(cudaEventRecord(pool.encode_done, stream[3]));
  CHECK(cudaEventSynchronize(pool.encode_done));

  if (phase_timing != nullptr) {
    float elapsed_ms = 0.0f;
    CHECK(cudaEventElapsedTime(&elapsed_ms, pool.setup_done, pool.data_phase_done));
    phase_timing->data_blocks_micros = static_cast<uint64_t>(elapsed_ms * 1000.0f);
    CHECK(cudaEventElapsedTime(&elapsed_ms, pool.data_phase_done, pool.encode_done));
    phase_timing->index_blocks_micros = static_cast<uint64_t>(elapsed_ms * 1000.0f);
  }

  // Keep the original compaction buffer ownership semantics: compaction returns
  // the shared pool buffer directly and relies on the existing single-encoder
  // scheduling discipline. GPU flush must not change compaction peak VRAM.
  if (phase_timing != nullptr) {
    phase_timing->snapshot_micros = 0;
  }
  *all_files_buffer_d = pool.all_files_buffer_d;
  delete[] restarts;
  delete[] restarts_last_data_block;
}
