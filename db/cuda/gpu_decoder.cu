#include "db/cuda/gpu_decoder.cuh"

#include <algorithm>
#include <vector>

#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>

#include "db/cuda/gpu_coding.cuh"
#include "db/cuda/gpu_options.cuh"
#include "db/cuda/gpu_struct.cuh"

namespace {

constexpr size_t kFooterEncodedLength = 48;
constexpr size_t kBlockTrailerSize = 5;
enum GPUDecodeErrorCode {
  kGPUDecodeOK = 0,
  kGPUDecodeCorruption = 1,
  kGPUDecodeUnsupported = 2,
};

__device__ inline void SetError(int* error_code, int code) {
  atomicCAS(error_code, 0, code);
}

__global__ void SetInputFileKernel(GPUInputFile* input_file_d, size_t level,
                                   char* file_d, size_t file_size,
                                   uint64_t file_number) {
  input_file_d->level = level;
  input_file_d->file = file_d;
  input_file_d->file_size = file_size;
  input_file_d->file_number = file_number;
}

__device__ bool DecodeBlockHandle(const char* p, const char* limit,
                                  GPUBlockHandle* handle, const char** next) {
  uint64_t offset = 0;
  uint64_t size = 0;
  const char* q = GPUGetVarint64Ptr(p, limit, &offset);
  if (q == nullptr) return false;
  q = GPUGetVarint64Ptr(q, limit, &size);
  if (q == nullptr) return false;
  handle->set_offset(offset);
  handle->set_size(size);
  if (next) *next = q;
  return true;
}

__device__ inline bool FooterHasValidMagic(const char* footer) {
  const uint32_t magic_lo = GPUDecodeFixed32(footer + kFooterEncodedLength - 8);
  const uint32_t magic_hi = GPUDecodeFixed32(footer + kFooterEncodedLength - 4);
  const uint64_t magic = (static_cast<uint64_t>(magic_hi) << 32) |
                         static_cast<uint64_t>(magic_lo);
  return magic == 0xdb4775248b80fb57ull;
}

__global__ void DecodeFooterKernel(const GPUInputFile* input_files,
                                   GPUBlockHandle* index_handles,
                                   int* error_code, size_t num_file) {
  const unsigned int file_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (file_idx >= num_file) return;
  const GPUInputFile& f = input_files[file_idx];
  if (f.file_size < kFooterEncodedLength) {
    SetError(error_code, kGPUDecodeCorruption);
    return;
  }
  const char* footer = f.file + f.file_size - kFooterEncodedLength;
  const char* limit = footer + kFooterEncodedLength;
  if (!FooterHasValidMagic(footer)) {
    SetError(error_code, kGPUDecodeCorruption);
    return;
  }
  GPUBlockHandle ignored, index;
  const char* p = footer;
  if (!DecodeBlockHandle(p, limit, &ignored, &p) ||
      !DecodeBlockHandle(p, limit, &index, &p)) {
    SetError(error_code, kGPUDecodeCorruption);
    return;
  }
  index_handles[file_idx] = index;
}

__global__ void DecodeIndexCountKernel(const GPUInputFile* input_files,
                                       const GPUBlockHandle* index_handles,
                                       uint32_t* block_counts,
                                       int* error_code, size_t num_file) {
  const unsigned int file_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (file_idx >= num_file) return;

  const GPUInputFile& f = input_files[file_idx];
  const GPUBlockHandle& h = index_handles[file_idx];

  if (h.offset() + h.size() + kBlockTrailerSize > f.file_size || h.size() < 4) {
    SetError(error_code, kGPUDecodeCorruption);
    return;
  }

  const unsigned char block_type =
      static_cast<unsigned char>(f.file[h.offset() + h.size()]);
  if (block_type != 0x0) {
    SetError(error_code, kGPUDecodeUnsupported);
    return;
  }

  const char* block = f.file + h.offset();
  const char* limit = block + h.size();
  const uint32_t num_restarts = GPUDecodeFixed32(limit - 4);

  const char* restarts = limit - 4 - num_restarts * 4;
  if (num_restarts == 0 || restarts < block) {
    SetError(error_code, kGPUDecodeCorruption);
    return;
  }

  block_counts[file_idx] = num_restarts;
}
__global__ void DecodeIndexEntriesKernel(const GPUInputFile* input_files,
                                         const GPUBlockHandle* index_handles,
                                         const uint32_t* file_block_offsets,
                                         GPUBlockHandle* data_handles,
                                         int* error_code, size_t num_file,
                                         uint32_t target_file_idx) {
  const uint32_t file_idx = target_file_idx;
  if (file_idx >= num_file) return;

  const GPUInputFile& f = input_files[file_idx];
  const GPUBlockHandle& index = index_handles[file_idx];

  if (index.offset() + index.size() + kBlockTrailerSize > f.file_size ||
      index.size() < 4) {
    SetError(error_code, kGPUDecodeCorruption);
    return;
  }

  const unsigned char block_type =
      static_cast<unsigned char>(f.file[index.offset() + index.size()]);
  if (block_type != 0x0) {
    SetError(error_code, kGPUDecodeUnsupported);
    return;
  }

  const char* block = f.file + index.offset();
  const char* limit = block + index.size();

  const uint32_t num_restarts = GPUDecodeFixed32(limit - 4);
  if (num_restarts == 0) {
    SetError(error_code, kGPUDecodeCorruption);
    return;
  }

  const char* restarts = limit - 4 - num_restarts * 4;
  if (restarts < block) {
    SetError(error_code, kGPUDecodeCorruption);
    return;
  }

  const uint32_t entry_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (entry_idx >= num_restarts) return;

  const uint32_t restart_offset = GPUDecodeFixed32(restarts + entry_idx * 4);
  const uint32_t next_restart_offset =
      (entry_idx + 1 < num_restarts)
          ? GPUDecodeFixed32(restarts + (entry_idx + 1) * 4)
          : static_cast<uint32_t>(restarts - block);

  if (restart_offset >= next_restart_offset ||
      next_restart_offset > static_cast<uint32_t>(restarts - block)) {
    SetError(error_code, kGPUDecodeCorruption);
    return;
  }

  const char* p = block + restart_offset;
  const char* entry_limit = block + next_restart_offset;

  uint32_t shared = 0, non_shared = 0, value_len = 0;
  p = GPUGetVarint32Ptr(p, entry_limit, &shared);
  if (p == nullptr) {
    SetError(error_code, kGPUDecodeCorruption);
    return;
  }
  p = GPUGetVarint32Ptr(p, entry_limit, &non_shared);
  if (p == nullptr) {
    SetError(error_code, kGPUDecodeCorruption);
    return;
  }
  p = GPUGetVarint32Ptr(p, entry_limit, &value_len);
  if (p == nullptr || shared != 0) {
    SetError(error_code, kGPUDecodeCorruption);
    return;
  }
  if (p + non_shared + value_len > entry_limit) {
    SetError(error_code, kGPUDecodeCorruption);
    return;
  }

  p += non_shared;  // skip separator key bytes

  GPUBlockHandle handle;
  if (!DecodeBlockHandle(p, p + value_len, &handle, nullptr)) {
    SetError(error_code, kGPUDecodeCorruption);
    return;
  }

  data_handles[file_block_offsets[file_idx] + entry_idx] = handle;
}

__device__ uint32_t CountEntriesInDataBlock(const char* block, uint32_t block_size,
                                            int* error_code) {
  if (block_size < 4) {
    SetError(error_code, kGPUDecodeCorruption);
    return 0;
  }
  const char* limit = block + block_size;
  const uint32_t num_restarts = GPUDecodeFixed32(limit - 4);
  if (num_restarts == 0) {
    SetError(error_code, kGPUDecodeCorruption);
    return 0;
  }
  const char* restarts = limit - 4 - num_restarts * 4;
  if (restarts < block) {
    SetError(error_code, kGPUDecodeCorruption);
    return 0;
  }

  uint32_t count = 0;
  for (uint32_t ridx = 0; ridx < num_restarts; ++ridx) {
    const uint32_t restart_offset = GPUDecodeFixed32(restarts + ridx * 4);
    const uint32_t next_offset =
        (ridx + 1 < num_restarts) ? GPUDecodeFixed32(restarts + (ridx + 1) * 4)
                                  : static_cast<uint32_t>(restarts - block);
    if (restart_offset >= next_offset || block + next_offset > restarts) {
      SetError(error_code, kGPUDecodeCorruption);
      return 0;
    }
    const char* p = block + restart_offset;
    const char* seg_limit = block + next_offset;
    while (p < seg_limit) {
      uint32_t shared = 0, non_shared = 0, value_len = 0;
      p = GPUGetVarint32Ptr(p, seg_limit, &shared);
      if (p == nullptr) { SetError(error_code, kGPUDecodeCorruption); return 0; }
      p = GPUGetVarint32Ptr(p, seg_limit, &non_shared);
      if (p == nullptr) { SetError(error_code, kGPUDecodeCorruption); return 0; }
      p = GPUGetVarint32Ptr(p, seg_limit, &value_len);
      if (p == nullptr) { SetError(error_code, kGPUDecodeCorruption); return 0; }
      if (p + non_shared + value_len > seg_limit) {
        SetError(error_code, kGPUDecodeCorruption);
        return 0;
      }
      p += non_shared + value_len;
      ++count;
    }
  }
  return count;
}

__global__ void CountDataBlockEntriesKernel(const GPUInputFile* input_files,
                                            const GPUBlockHandle* data_handles,
                                            const uint32_t* file_for_block,
                                            uint32_t* block_entry_counts,
                                            int* error_code,
                                            size_t num_blocks) {
  const unsigned int block_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (block_idx >= num_blocks) return;
  const uint32_t file_idx = file_for_block[block_idx];
  const GPUInputFile& f = input_files[file_idx];
  const GPUBlockHandle& h = data_handles[block_idx];
  if (h.offset() + h.size() + kBlockTrailerSize > f.file_size || h.size() < 4) {
    SetError(error_code, kGPUDecodeCorruption);
    return;
  }
  const unsigned char block_type =
      static_cast<unsigned char>(f.file[h.offset() + h.size()]);
  if (block_type != 0x0) {
    SetError(error_code, kGPUDecodeUnsupported);
    return;
  }
  block_entry_counts[block_idx] =
      CountEntriesInDataBlock(f.file + h.offset(), static_cast<uint32_t>(h.size()), error_code);
}

__device__ bool ParseInternalKeySequence(const char* full_key, uint64_t* sequence,
                                         unsigned char* type) {
  const uint64_t tag = GPUDecodeFixed64(full_key + kGPUUserKeySize);
  *sequence = tag >> 8;
  *type = static_cast<unsigned char>(tag & 0xff);
  return true;
}

__global__ void DecodeDataBlocksKernel(const GPUInputFile* input_files,
                                       const GPUBlockHandle* data_handles,
                                       const uint32_t* file_for_block,
                                       const uint32_t* block_output_offsets,
                                       GPUKeyValue* kvs,
                                       int* error_code,
                                       size_t num_blocks) {
  const unsigned int block_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (block_idx >= num_blocks) return;
  const uint32_t file_idx = file_for_block[block_idx];
  const GPUInputFile& f = input_files[file_idx];
  const GPUBlockHandle& h = data_handles[block_idx];

  if (h.offset() + h.size() + kBlockTrailerSize > f.file_size || h.size() < 4) {
    SetError(error_code, kGPUDecodeCorruption);
    return;
  }

  const unsigned char block_type =
      static_cast<unsigned char>(f.file[h.offset() + h.size()]);
  if (block_type != 0x0) {
    SetError(error_code, kGPUDecodeUnsupported);
    return;
  }

  const char* block = f.file + h.offset();
  const char* limit = block + h.size();
  const uint32_t num_restarts = GPUDecodeFixed32(limit - 4);
  if (num_restarts == 0) {
    SetError(error_code, kGPUDecodeCorruption);
    return;
  }
  const char* restarts = limit - 4 - num_restarts * 4;
  if (restarts < block) {
    SetError(error_code, kGPUDecodeCorruption);
    return;
  }
  uint32_t out = block_output_offsets[block_idx];

  for (uint32_t ridx = 0; ridx < num_restarts; ++ridx) {
    const uint32_t restart_offset = GPUDecodeFixed32(restarts + ridx * 4);
    const uint32_t next_offset =
        (ridx + 1 < num_restarts) ? GPUDecodeFixed32(restarts + (ridx + 1) * 4)
                                  : static_cast<uint32_t>(restarts - block);
    if (restart_offset >= next_offset || block + next_offset > restarts) {
      SetError(error_code, kGPUDecodeCorruption);
      return;
    }
    const char* p = block + restart_offset;
    const char* seg_limit = block + next_offset;
    char prev_key[kGPUInternalKeySize];
    for (size_t i = 0; i < kGPUInternalKeySize; ++i) prev_key[i] = 0;

    while (p < seg_limit) {
      uint32_t shared = 0, non_shared = 0, value_len = 0;
      const char* q = GPUGetVarint32Ptr(p, seg_limit, &shared);
      if (q == nullptr) { SetError(error_code, kGPUDecodeCorruption); return; }
      q = GPUGetVarint32Ptr(q, seg_limit, &non_shared);
      if (q == nullptr) { SetError(error_code, kGPUDecodeCorruption); return; }
      q = GPUGetVarint32Ptr(q, seg_limit, &value_len);
      if (q == nullptr) { SetError(error_code, kGPUDecodeCorruption); return; }
      if (shared + non_shared != kGPUInternalKeySize ||
          q + non_shared + value_len > seg_limit) {
        SetError(error_code, kGPUDecodeUnsupported);
        return;
      }

      GPUKeyValue kv;
      if (shared > 0) {
        memcpy(kv.key, prev_key, shared);
      }
      memcpy(kv.key + shared, q, non_shared);
      memcpy(prev_key, kv.key, kGPUInternalKeySize);
      q += non_shared;

      if (value_len != kGPUValueRefSize ||
          static_cast<unsigned char>(q[0]) != 0xF1) {
        SetError(error_code, kGPUDecodeUnsupported);
        return;
      }
      memcpy(kv.value, q, value_len);
      q += value_len;

      unsigned char type = 0;
      ParseInternalKeySequence(kv.key, &kv.sequence, &type);
      if (type != 1) {
        SetError(error_code, kGPUDecodeUnsupported);
        return;
      }
      kv.key[kGPUInternalKeySize] = '\0';
      kv.value[kGPUValueRefSize] = '\0';
      kvs[out++] = kv;
      p = q;
    }
  }
}

}  // namespace

void MallocInputFiles(GPUInputFile** input_files_d, size_t num_file) {
  GPU_CHECK(cudaMalloc(input_files_d, num_file * sizeof(GPUInputFile)));
}

void AddInputFile(size_t level, const std::string& file, uint64_t file_number,
                  GPUInputFile* input_file_d) {
  char* file_d = nullptr;
  GPU_CHECK(cudaMalloc(&file_d, file.size()));
  GPU_CHECK(cudaMemcpy(file_d, file.data(), file.size(), cudaMemcpyHostToDevice));
  SetInputFileKernel<<<1, 1>>>(input_file_d, level, file_d, file.size(), file_number);
  GPU_CHECK(cudaGetLastError());
}

void ReleaseInputFiles(GPUInputFile* input_files_d, size_t num_inputs) {
  if (input_files_d == nullptr) return;
  std::vector<GPUInputFile> inputs(num_inputs);
  GPU_CHECK(cudaMemcpy(inputs.data(), input_files_d, sizeof(GPUInputFile) * num_inputs,
                       cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < num_inputs; ++i) {
    if (inputs[i].file != nullptr) {
      GPU_CHECK(cudaFree(inputs[i].file));
    }
  }
  GPU_CHECK(cudaFree(input_files_d));
}

void ReleaseSource(GPUInputFile* input_files_d, GPUKeyValue* key_value_d,
                   size_t num_inputs) {
  if (key_value_d != nullptr) GPU_CHECK(cudaFree(key_value_d));
  ReleaseInputFiles(input_files_d, num_inputs);
}

leveldb::Status DecodeSSTables(size_t num_file, GPUInputFile* input_files_d,
                      size_t& all_num_kv, GPUKeyValue** key_value_d) {
  all_num_kv = 0;
  *key_value_d = nullptr;
  if (num_file == 0) return leveldb::Status::OK();

  int* error_code_d = nullptr;
  GPU_CHECK(cudaMalloc(&error_code_d, sizeof(int)));
  GPU_CHECK(cudaMemset(error_code_d, 0, sizeof(int)));

  const size_t file_block = 256;
  const size_t file_grid = (num_file + file_block - 1) / file_block;
  GPUBlockHandle* index_handles_d = nullptr;
  GPU_CHECK(cudaMalloc(&index_handles_d, sizeof(GPUBlockHandle) * num_file));
  DecodeFooterKernel<<<file_grid, file_block>>>(input_files_d, index_handles_d,
                                                error_code_d, num_file);
  GPU_CHECK(cudaGetLastError());
  GPU_CHECK(cudaDeviceSynchronize());

  uint32_t* block_counts_d = nullptr;
  GPU_CHECK(cudaMalloc(&block_counts_d, sizeof(uint32_t) * num_file));
  DecodeIndexCountKernel<<<file_grid, file_block>>>(input_files_d, index_handles_d,
                                                    block_counts_d, error_code_d,
                                                    num_file);
  GPU_CHECK(cudaGetLastError());
  GPU_CHECK(cudaDeviceSynchronize());

  int error_code = 0;
  GPU_CHECK(cudaMemcpy(&error_code, error_code_d, sizeof(int), cudaMemcpyDeviceToHost));
  if (error_code != 0) {
    cudaFree(block_counts_d);
    cudaFree(index_handles_d);
    cudaFree(error_code_d);
    return error_code == kGPUDecodeUnsupported
               ? leveldb::Status::NotSupported("GPU compaction only supports fixed 16B keys and 13B ValueRef values")
               : leveldb::Status::Corruption("GPU SST decode failed while parsing footer/index block");
  }

  std::vector<uint32_t> block_counts(num_file);
  GPU_CHECK(cudaMemcpy(block_counts.data(), block_counts_d, sizeof(uint32_t) * num_file,
                       cudaMemcpyDeviceToHost));
  std::vector<uint32_t> file_block_offsets(num_file, 0);
  size_t num_blocks = 0;
  for (size_t i = 0; i < num_file; ++i) {
    file_block_offsets[i] = static_cast<uint32_t>(num_blocks);
    num_blocks += block_counts[i];
  }

  if (num_blocks == 0) {
    cudaFree(block_counts_d);
    cudaFree(index_handles_d);
    cudaFree(error_code_d);
    return leveldb::Status::OK();
  }

  GPUBlockHandle* data_handles_d = nullptr;
  uint32_t* file_block_offsets_d = nullptr;
  GPU_CHECK(cudaMalloc(&data_handles_d, sizeof(GPUBlockHandle) * num_blocks));
  GPU_CHECK(cudaMalloc(&file_block_offsets_d, sizeof(uint32_t) * num_file));
  GPU_CHECK(cudaMemcpy(file_block_offsets_d, file_block_offsets.data(),
                       sizeof(uint32_t) * num_file, cudaMemcpyHostToDevice));

  constexpr uint32_t kIndexEntryThreads = 256;

  for (size_t i = 0; i < num_file; ++i) {
    if (block_counts[i] == 0) continue;

    const uint32_t threads = kIndexEntryThreads;
    const uint32_t grid_x =
        (block_counts[i] + threads - 1) / threads;

    DecodeIndexEntriesKernel<<<grid_x, threads>>>(
        input_files_d,
        index_handles_d,
        file_block_offsets_d,
        data_handles_d,
        error_code_d,
        num_file,
        static_cast<uint32_t>(i));

    GPU_CHECK(cudaGetLastError());
  }
  GPU_CHECK(cudaDeviceSynchronize());
  GPU_CHECK(cudaMemcpy(&error_code, error_code_d, sizeof(int), cudaMemcpyDeviceToHost));
  if (error_code != 0) {
    cudaFree(file_block_offsets_d);
    cudaFree(data_handles_d);
    cudaFree(block_counts_d);
    cudaFree(index_handles_d);
    cudaFree(error_code_d);
    return error_code == kGPUDecodeUnsupported
               ? leveldb::Status::NotSupported("GPU compaction only supports fixed 16B keys and 13B ValueRef values")
               : leveldb::Status::Corruption("GPU SST decode failed while parsing data block handles");
  }

  std::vector<uint32_t> file_for_block(num_blocks, 0);
  for (size_t i = 0; i < num_file; ++i) {
    for (uint32_t j = 0; j < block_counts[i]; ++j) {
      file_for_block[file_block_offsets[i] + j] = static_cast<uint32_t>(i);
    }
  }
  uint32_t* file_for_block_d = nullptr;
  uint32_t* block_entry_counts_d = nullptr;
  GPU_CHECK(cudaMalloc(&file_for_block_d, sizeof(uint32_t) * num_blocks));
  GPU_CHECK(cudaMalloc(&block_entry_counts_d, sizeof(uint32_t) * num_blocks));
  GPU_CHECK(cudaMemcpy(file_for_block_d, file_for_block.data(),
                       sizeof(uint32_t) * num_blocks, cudaMemcpyHostToDevice));

  const size_t block = 256;
  const size_t grid = (num_blocks + block - 1) / block;
  CountDataBlockEntriesKernel<<<grid, block>>>(input_files_d, data_handles_d,
                                               file_for_block_d,
                                               block_entry_counts_d,
                                               error_code_d, num_blocks);
  GPU_CHECK(cudaGetLastError());
  GPU_CHECK(cudaDeviceSynchronize());
  GPU_CHECK(cudaMemcpy(&error_code, error_code_d, sizeof(int), cudaMemcpyDeviceToHost));
  if (error_code != 0) {
    cudaFree(block_entry_counts_d);
    cudaFree(file_for_block_d);
    cudaFree(file_block_offsets_d);
    cudaFree(data_handles_d);
    cudaFree(block_counts_d);
    cudaFree(index_handles_d);
    cudaFree(error_code_d);
    return error_code == kGPUDecodeUnsupported
               ? leveldb::Status::NotSupported("GPU compaction only supports fixed 16B keys and 13B ValueRef values")
               : leveldb::Status::Corruption("GPU SST decode failed while counting data block entries");
  }

  thrust::device_ptr<uint32_t> entry_counts_ptr(block_entry_counts_d);
  thrust::device_vector<uint32_t> block_offsets_vec(num_blocks + 1, 0);
  thrust::exclusive_scan(thrust::device, entry_counts_ptr,
                         entry_counts_ptr + num_blocks,
                         block_offsets_vec.begin());
  uint32_t total32 = 0;
  if (num_blocks > 0) {
    uint32_t last_offset = 0, last_count = 0;
    GPU_CHECK(cudaMemcpy(&last_offset,
                         thrust::raw_pointer_cast(block_offsets_vec.data()) + num_blocks - 1,
                         sizeof(uint32_t), cudaMemcpyDeviceToHost));
    GPU_CHECK(cudaMemcpy(&last_count, block_entry_counts_d + num_blocks - 1,
                         sizeof(uint32_t), cudaMemcpyDeviceToHost));
    total32 = last_offset + last_count;
  }
  all_num_kv = total32;
  if (all_num_kv == 0) {
    cudaFree(block_entry_counts_d);
    cudaFree(file_for_block_d);
    cudaFree(file_block_offsets_d);
    cudaFree(data_handles_d);
    cudaFree(block_counts_d);
    cudaFree(index_handles_d);
    cudaFree(error_code_d);
    return leveldb::Status::OK();
  }

  uint32_t* block_output_offsets_d = nullptr;
  GPU_CHECK(cudaMalloc(&block_output_offsets_d, sizeof(uint32_t) * num_blocks));
  GPU_CHECK(cudaMemcpy(block_output_offsets_d,
                       thrust::raw_pointer_cast(block_offsets_vec.data()),
                       sizeof(uint32_t) * num_blocks,
                       cudaMemcpyDeviceToDevice));

  GPU_CHECK(cudaMalloc(key_value_d, sizeof(GPUKeyValue) * all_num_kv));
  DecodeDataBlocksKernel<<<grid, block>>>(input_files_d, data_handles_d,
                                          file_for_block_d, block_output_offsets_d,
                                          *key_value_d, error_code_d, num_blocks);
  GPU_CHECK(cudaGetLastError());
  GPU_CHECK(cudaDeviceSynchronize());
  GPU_CHECK(cudaMemcpy(&error_code, error_code_d, sizeof(int), cudaMemcpyDeviceToHost));

  cudaFree(block_output_offsets_d);
  cudaFree(block_entry_counts_d);
  cudaFree(file_for_block_d);
  cudaFree(file_block_offsets_d);
  cudaFree(data_handles_d);
  cudaFree(block_counts_d);
  cudaFree(index_handles_d);
  cudaFree(error_code_d);

  if (error_code != 0) {
    if (*key_value_d != nullptr) {
      cudaFree(*key_value_d);
      *key_value_d = nullptr;
    }
    return error_code == kGPUDecodeUnsupported
               ? leveldb::Status::NotSupported("GPU compaction only supports fixed 16B keys and 13B ValueRef values")
               : leveldb::Status::Corruption("GPU SST decode failed while decoding standard LevelDB data blocks");
  }
  return leveldb::Status::OK();
}

