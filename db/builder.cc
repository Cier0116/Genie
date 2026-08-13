#include "db/builder.h"

#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <deque>
#include <future>
#include <vector>

#if defined(LEVELDB_USE_CUDA)
#include <cuda_runtime.h>

#include "db/cuda/gpu_encoder.cuh"
#include "db/cuda/gpu_sort.cuh"
#endif

#include "db/core_timing_stats.h"
#include "db/cuda/gpu_options.cuh"
#include "db/dbformat.h"
#include "db/filename.h"
#include "db/table_cache.h"
#include "db/version_edit.h"
#include "leveldb/db.h"
#include "leveldb/env.h"
#include "leveldb/iterator.h"
#include "table/block_builder.h"
#include "table/format.h"
#include "util/coding.h"
#include "util/crc32c.h"
#include "util/logging.h"

namespace leveldb {

namespace {

constexpr size_t kGPUCompactionWriteParallelism = 2;
constexpr size_t kGPUCompactionOutputChunkBytes = 4 * 1024 * 1024;
constexpr size_t kGPUFlushUploadStreams = 2;
constexpr size_t kGPUFlushStagingChunkKV = 128 * 1024;
constexpr size_t kGPUFlushInitialCapacityKV = 1024 * 1024;

#if defined(LEVELDB_USE_CUDA)
constexpr uint64_t kGPUFlushDefaultMinKV = 64 * 1024;
constexpr uint64_t kGPUFlushDefaultMinFreeMiB = 4096;
constexpr uint64_t kGPUFlushDefaultMaxProjectedMiB = 512;
constexpr uint64_t kMiB = 1024ull * 1024ull;

uint64_t ParseUint64EnvOrDefault(const char* name, uint64_t default_value) {
  const char* value = std::getenv(name);
  if (value == nullptr || *value == '\0') return default_value;
  char* end = nullptr;
  const unsigned long long parsed = std::strtoull(value, &end, 10);
  if (end == value || (end != nullptr && *end != '\0')) return default_value;
  return static_cast<uint64_t>(parsed);
}

bool GPUFlushExplicitlyEnabled() {
  static const bool enabled = []() {
    const char* value = std::getenv("LEVELDB_ENABLE_GPU_FLUSH");
    if (value == nullptr || *value == '\0') return false;
    if (std::strcmp(value, "0") == 0) return false;
    if (std::strcmp(value, "false") == 0) return false;
    if (std::strcmp(value, "FALSE") == 0) return false;
    return true;
  }();
  return enabled;
}


size_t GPUFlushActiveUploadStreams() {
  const uint64_t parsed = ParseUint64EnvOrDefault(
      "LEVELDB_GPU_FLUSH_UPLOAD_STREAMS", kGPUFlushUploadStreams);
  if (parsed == 0) return 1;
  return static_cast<size_t>(std::min<uint64_t>(parsed, kGPUFlushUploadStreams));
}

size_t GPUFlushStagingChunkKVRuntime() {
  const uint64_t parsed = ParseUint64EnvOrDefault(
      "LEVELDB_GPU_FLUSH_STAGE_KV", kGPUFlushStagingChunkKV);
  if (parsed == 0) return kGPUFlushStagingChunkKV;
  return static_cast<size_t>(parsed);
}

size_t GPUFlushOutputChunkBytesRuntime() {
  const uint64_t parsed = ParseUint64EnvOrDefault(
      "LEVELDB_GPU_FLUSH_OUTPUT_CHUNK_BYTES", kGPUCompactionOutputChunkBytes);
  if (parsed == 0) return kGPUCompactionOutputChunkBytes;
  return static_cast<size_t>(parsed);
}

bool GPUFlushConflictsActive() {
  constexpr uint32_t kConflictMask = kBackgroundActivityCompaction |
                                     kBackgroundActivityGPUCompaction |
                                     kBackgroundActivityGC;
  return (GetBackgroundActivityMask() & kConflictMask) != 0;
}

uint64_t EstimateGPUFlushProjectedBytes(uint64_t total_num_kv) {
  // Conservative upper bound for the device-side working set used by the
  // experimental GPU flush path: uploaded GPUKeyValue array + encoded data
  // blocks + modest temporary overhead.
  const uint64_t upload_bytes = total_num_kv * sizeof(GPUKeyValue);
  const uint64_t encoded_bytes =
      total_num_kv * static_cast<uint64_t>(kGPUInternalKeySize + kGPUValueRefSize + 24);
  const uint64_t overhead_bytes = 32ull * kMiB;
  return upload_bytes + encoded_bytes + overhead_bytes;
}

Status CheckGPUFlushVRAMBudget(uint64_t total_num_kv) {
  size_t free_bytes = 0;
  size_t total_bytes = 0;
  const cudaError_t info_status = cudaMemGetInfo(&free_bytes, &total_bytes);
  if (info_status != cudaSuccess) {
    return Status::IOError("cudaMemGetInfo for GPU flush", cudaGetErrorString(info_status));
  }

  const uint64_t min_free_bytes =
      ParseUint64EnvOrDefault("LEVELDB_GPU_FLUSH_MIN_FREE_MIB", kGPUFlushDefaultMinFreeMiB) * kMiB;
  if (static_cast<uint64_t>(free_bytes) < min_free_bytes) {
    return Status::NotSupported("GPU flush skipped: low free VRAM");
  }

  const uint64_t max_projected_bytes =
      ParseUint64EnvOrDefault("LEVELDB_GPU_FLUSH_MAX_PROJECTED_MIB", kGPUFlushDefaultMaxProjectedMiB) * kMiB;
  const uint64_t projected_bytes = EstimateGPUFlushProjectedBytes(total_num_kv);
  if (projected_bytes > max_projected_bytes) {
    return Status::NotSupported("GPU flush skipped: projected VRAM too large");
  }

  if (projected_bytes + min_free_bytes > static_cast<uint64_t>(free_bytes)) {
    return Status::NotSupported("GPU flush skipped: insufficient VRAM headroom");
  }
  return Status::OK();
}

#endif  // defined(LEVELDB_USE_CUDA)

uint32_t RestartCountForEntries(size_t num_entries) {
  if (num_entries == 0) return 1;
  return static_cast<uint32_t>((num_entries + BlockRestartInterval - 1) /
                               BlockRestartInterval);
}

#if defined(LEVELDB_USE_CUDA)

void AppendRawBlockWithTrailer(std::string* dst, const Slice& block_contents,
                               CompressionType type) {
  dst->append(block_contents.data(), block_contents.size());
  char trailer[kBlockTrailerSize];
  trailer[0] = static_cast<char>(type);
  uint32_t crc = crc32c::Value(block_contents.data(), block_contents.size());
  crc = crc32c::Extend(crc, trailer, 1);
  EncodeFixed32(trailer + 1, crc32c::Mask(crc));
  dst->append(trailer, kBlockTrailerSize);
}


void BuildGPUFlushIndexBlock(const Options& options,
                             const std::vector<GPUFlushBlockPlan>& block_plans,
                             std::string* index_block_with_trailer) {
  index_block_with_trailer->clear();
  if (block_plans.empty()) return;

  Options index_options = options;
  index_options.block_restart_interval = 1;
  BlockBuilder index_builder(&index_options);

  for (size_t i = 0; i < block_plans.size(); ++i) {
    BlockHandle handle;
    handle.set_offset(block_plans[i].file_offset);
    handle.set_size(block_plans[i].raw_size);

    char handle_encoding[20];
    char* handle_ptr = handle_encoding;
    handle_ptr = EncodeVarint64(handle_ptr, handle.offset());
    handle_ptr = EncodeVarint64(handle_ptr, handle.size());

    index_builder.Add(Slice(block_plans[i].last_key, kGPUInternalKeySize),
                      Slice(handle_encoding,
                            static_cast<size_t>(handle_ptr - handle_encoding)));
  }

  AppendRawBlockWithTrailer(index_block_with_trailer, index_builder.Finish(),
                            kNoCompression);
}

#endif  // defined(LEVELDB_USE_CUDA)

Status BuildTableOnCPU(const std::string& dbname, Env* env,
                       const Options& options, TableCache* table_cache,
                       Iterator* iter, FileMetaData* meta,
                       uint64_t* verify_micros) {
  meta->file_size = 0;
  if (verify_micros != nullptr) *verify_micros = 0;

  Status s;
  iter->SeekToFirst();
  const std::string fname = TableFileName(dbname, meta->number);
  if (iter->Valid()) {
    WritableFile* file = nullptr;
    s = env->NewWritableFile(fname, &file);
    if (!s.ok()) {
      return s;
    }

    auto* builder = new TableBuilder(options, file);
    meta->smallest.DecodeFrom(iter->key());
    Slice key;
    for (; iter->Valid(); iter->Next()) {
      key = iter->key();
      builder->Add(key, iter->value());
    }
    if (!key.empty()) {
      meta->largest.DecodeFrom(key);
    }

    s = builder->Finish();
    if (s.ok()) {
      meta->file_size = builder->FileSize();
      assert(meta->file_size > 0);
    }
    delete builder;

    if (s.ok()) {
      s = file->Close();
    }
    delete file;
    file = nullptr;

    if (s.ok()) {
      const uint64_t verify_start = env->NowMicros();
      Iterator* it =
          table_cache->NewIterator(ReadOptions(), meta->number, meta->file_size);
      s = it->status();
      delete it;
      if (verify_micros != nullptr) {
        *verify_micros = env->NowMicros() - verify_start;
      }
    }
  }

  if (!iter->status().ok()) {
    s = iter->status();
  }

  if (!s.ok() || meta->file_size == 0) {
    env->RemoveFile(fname);
  }
  return s;
}

#if defined(LEVELDB_USE_CUDA)

Status CudaStatus(cudaError_t error, const char* context) {
  if (error == cudaSuccess) return Status::OK();
  return Status::IOError(context, cudaGetErrorString(error));
}

struct GPUOutputChunkPipeline {
  cudaStream_t stream = nullptr;
  char* host_buffers[2]{nullptr, nullptr};
  size_t capacity = 0;

  ~GPUOutputChunkPipeline() {
    if (host_buffers[0] != nullptr) cudaFreeHost(host_buffers[0]);
    if (host_buffers[1] != nullptr) cudaFreeHost(host_buffers[1]);
    if (stream != nullptr) cudaStreamDestroy(stream);
  }

  Status Ensure(size_t required_bytes) {
    const size_t target = std::max(required_bytes, kGPUCompactionOutputChunkBytes);
    if (stream == nullptr) {
      Status s =
          CudaStatus(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                     "cudaStreamCreateWithFlags for GPU output pipeline");
      if (!s.ok()) return s;
    }
    if (capacity >= target && host_buffers[0] != nullptr &&
        host_buffers[1] != nullptr) {
      return Status::OK();
    }
    if (host_buffers[0] != nullptr) {
      cudaFreeHost(host_buffers[0]);
      host_buffers[0] = nullptr;
    }
    if (host_buffers[1] != nullptr) {
      cudaFreeHost(host_buffers[1]);
      host_buffers[1] = nullptr;
    }
    Status s = CudaStatus(
        cudaHostAlloc(reinterpret_cast<void**>(&host_buffers[0]), target,
                      cudaHostAllocDefault),
        "cudaHostAlloc for GPU output pipeline buffer 0");
    if (!s.ok()) return s;
    s = CudaStatus(cudaHostAlloc(reinterpret_cast<void**>(&host_buffers[1]), target,
                                 cudaHostAllocDefault),
                   "cudaHostAlloc for GPU output pipeline buffer 1");
    if (!s.ok()) {
      cudaFreeHost(host_buffers[0]);
      host_buffers[0] = nullptr;
      return s;
    }
    capacity = target;
    return Status::OK();
  }
};

GPUOutputChunkPipeline& GetGPUOutputChunkPipeline() {
  thread_local GPUOutputChunkPipeline pipeline;
  return pipeline;
}

struct GPUFlushStagingPipeline {
  cudaStream_t streams[kGPUFlushUploadStreams]{};
  cudaEvent_t ready[kGPUFlushUploadStreams]{};
  GPUKeyValue* host_buffers[kGPUFlushUploadStreams]{};
  size_t capacity_kv = 0;

  ~GPUFlushStagingPipeline() {
    for (size_t i = 0; i < kGPUFlushUploadStreams; ++i) {
      if (host_buffers[i] != nullptr) cudaFreeHost(host_buffers[i]);
      if (ready[i] != nullptr) cudaEventDestroy(ready[i]);
      if (streams[i] != nullptr) cudaStreamDestroy(streams[i]);
    }
  }

  Status Ensure(size_t required_kv) {
    const size_t active_streams = GPUFlushActiveUploadStreams();
    const size_t target_kv = std::max(required_kv, static_cast<size_t>(1));
    for (size_t i = 0; i < active_streams; ++i) {
      if (streams[i] == nullptr) {
        Status s = CudaStatus(
            cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking),
            "cudaStreamCreateWithFlags for GPU flush upload stream");
        if (!s.ok()) return s;
      }
      if (ready[i] == nullptr) {
        Status s = CudaStatus(cudaEventCreateWithFlags(&ready[i], cudaEventDisableTiming),
                              "cudaEventCreateWithFlags for GPU flush upload event");
        if (!s.ok()) return s;
      }
    }
    if (capacity_kv >= target_kv) return Status::OK();
    for (size_t i = 0; i < active_streams; ++i) {
      if (host_buffers[i] != nullptr) {
        cudaFreeHost(host_buffers[i]);
        host_buffers[i] = nullptr;
      }
      Status s = CudaStatus(
          cudaHostAlloc(reinterpret_cast<void**>(&host_buffers[i]),
                        target_kv * sizeof(GPUKeyValue), cudaHostAllocDefault),
          "cudaHostAlloc for GPU flush staging buffer");
      if (!s.ok()) return s;
    }
    capacity_kv = target_kv;
    return Status::OK();
  }
};

GPUFlushStagingPipeline& GetGPUFlushStagingPipeline() {
  thread_local GPUFlushStagingPipeline pipeline;
  return pipeline;
}

struct GPUOutputServiceTimingSample {
  uint64_t write_micros = 0;
  uint64_t sync_micros = 0;
  uint64_t verify_micros = 0;
};

void PrepareSingleGPUFlushLayout(size_t total_num_kv,
                                 std::vector<SSTableInfo>* infos) {
  infos->clear();
  if (total_num_kv == 0) return;

  const size_t num_data_block =
      (total_num_kv + num_kv_data_block - 1) / num_kv_data_block;
  const size_t num_kv_last_data_block = total_num_kv % num_kv_data_block;
  const uint32_t num_restarts_last_data_block =
      RestartCountForEntries(num_kv_last_data_block == 0 ? num_kv_data_block
                                                         : num_kv_last_data_block);
  infos->push_back({num_data_block, num_restarts_last_data_block, total_num_kv,
                    num_kv_last_data_block});
}

Status EncodeOneGPUFlushKV(const Slice& key, const Slice& value,
                           GPUKeyValue* kv) {
  if (key.size() != kGPUInternalKeySize) {
    return Status::NotSupported(
        "GPU flush requires fixed 16-byte user keys (24-byte internal keys)");
  }
  if (value.size() != kGPUValueRefSize) {
    return Status::NotSupported(
        "GPU flush requires fixed 13-byte value references");
  }

  ParsedInternalKey parsed_key;
  if (!ParseInternalKey(key, &parsed_key)) {
    return Status::Corruption("GPU flush saw an invalid internal key");
  }
  if (parsed_key.type != kTypeValue) {
    return Status::NotSupported(
        "GPU flush currently supports only value entries (no tombstones)");
  }

  ValueID root_handle = 0;
  uint32_t value_len = 0;
  if (!DecodeValueRef(value, &root_handle, &value_len)) {
    (void)root_handle;
    (void)value_len;
    return Status::NotSupported(
        "GPU flush currently supports only separated value references");
  }

  std::memcpy(kv->key, key.data(), kGPUInternalKeySize);
  kv->key[kGPUInternalKeySize] = '\0';
  std::memcpy(kv->value, value.data(), kGPUValueRefSize);
  kv->value[kGPUValueRefSize] = '\0';
  kv->sequence = parsed_key.sequence;
  return Status::OK();
}

Status DrainGPUFlushUploads(const bool slot_busy[kGPUFlushUploadStreams],
                            GPUFlushStagingPipeline* pipeline,
                            Env* env, uint64_t* wait_micros) {
  const size_t active_streams = GPUFlushActiveUploadStreams();
  for (size_t i = 0; i < active_streams; ++i) {
    if (!slot_busy[i]) continue;
    const uint64_t wait_start = env->NowMicros();
    Status s = CudaStatus(cudaEventSynchronize(pipeline->ready[i]),
                          "cudaEventSynchronize for GPU flush upload");
    if (wait_micros != nullptr) {
      *wait_micros += env->NowMicros() - wait_start;
    }
    if (!s.ok()) return s;
  }
  return Status::OK();
}

Status EnsureGPUFlushDeviceCapacity(size_t required_kv, size_t uploaded_kv,
                                    GPUKeyValue** key_values_d,
                                    size_t* capacity_kv,
                                    bool slot_busy[kGPUFlushUploadStreams],
                                    GPUFlushStagingPipeline* pipeline, Env* env,
                                    GPUFlushTimingSample* timing) {
  if (required_kv <= *capacity_kv) return Status::OK();

  Status s =
      DrainGPUFlushUploads(slot_busy, pipeline, env,
                           timing ? &timing->upload_wait_micros : nullptr);
  if (!s.ok()) return s;
  const size_t active_streams = GPUFlushActiveUploadStreams();
  for (size_t i = 0; i < active_streams; ++i) {
    slot_busy[i] = false;
  }

  const bool is_realloc = (*capacity_kv != 0);
  size_t new_capacity = (*capacity_kv == 0)
                            ? kGPUFlushInitialCapacityKV
                            : *capacity_kv;
  while (new_capacity < required_kv) {
    new_capacity *= 2;
  }

  const uint64_t grow_start = env->NowMicros();
  GPUKeyValue* new_buffer_d = nullptr;
  s = CudaStatus(cudaMalloc(reinterpret_cast<void**>(&new_buffer_d),
                            new_capacity * sizeof(GPUKeyValue)),
                 "cudaMalloc GPU flush grown key/value buffer");
  if (!s.ok()) return s;

  if (*key_values_d != nullptr && uploaded_kv > 0) {
    s = CudaStatus(cudaMemcpy(new_buffer_d, *key_values_d,
                              uploaded_kv * sizeof(GPUKeyValue),
                              cudaMemcpyDeviceToDevice),
                   "cudaMemcpy GPU flush grow buffer");
    if (!s.ok()) {
      cudaFree(new_buffer_d);
      return s;
    }
  }

  if (*key_values_d != nullptr) {
    cudaFree(*key_values_d);
  }
  *key_values_d = new_buffer_d;
  *capacity_kv = new_capacity;
  if (timing != nullptr) {
    timing->grow_micros += env->NowMicros() - grow_start;
    if (is_realloc) {
      timing->grow_count += 1;
    }
    timing->device_capacity_bytes = (*capacity_kv) * sizeof(GPUKeyValue);
  }
  return Status::OK();
}

Status UploadGPUFlushInputsSinglePass(
    Iterator* iter, Env* env, GPUKeyValue** key_values_d,
    uint64_t* total_num_kv, InternalKey* smallest, InternalKey* largest,
    GPUFlushTimingSample* timing) {
  if (key_values_d == nullptr || total_num_kv == nullptr || smallest == nullptr ||
      largest == nullptr) {
    return Status::InvalidArgument("GPU flush single-pass upload got null output");
  }

  auto& pipeline = GetGPUFlushStagingPipeline();
  const size_t chunk_kv = GPUFlushStagingChunkKVRuntime();
  const size_t active_streams = GPUFlushActiveUploadStreams();
  Status s = pipeline.Ensure(chunk_kv);
  if (!s.ok()) return s;

  if (timing != nullptr) {
    timing->staging_bytes = pipeline.capacity_kv * sizeof(GPUKeyValue) *
                            active_streams;
  }

  bool slot_busy[kGPUFlushUploadStreams] = {false, false};
  size_t capacity_kv = 0;
  size_t uploaded = 0;
  size_t chunk_index = 0;
  uint64_t first_submit_start = 0;
  bool first = true;
  const uint64_t marshal_start = env->NowMicros();

  iter->SeekToFirst();
  while (iter->Valid()) {
    const size_t slot = chunk_index % active_streams;
    if (slot_busy[slot]) {
      const uint64_t wait_start = env->NowMicros();
      s = CudaStatus(cudaEventSynchronize(pipeline.ready[slot]),
                     "cudaEventSynchronize for GPU flush upload slot");
      if (timing != nullptr) {
        timing->upload_wait_micros += env->NowMicros() - wait_start;
      }
      if (!s.ok()) {
        (void)DrainGPUFlushUploads(slot_busy, &pipeline, env,
                                   timing ? &timing->upload_wait_micros
                                          : nullptr);
        return s;
      }
      slot_busy[slot] = false;
    }

    size_t filled = 0;
    GPUKeyValue* staging = pipeline.host_buffers[slot];
    const uint64_t pack_start = env->NowMicros();
    for (; filled < chunk_kv && iter->Valid(); ++filled, iter->Next()) {
      const Slice key = iter->key();
      const Slice value = iter->value();
      s = EncodeOneGPUFlushKV(key, value, &staging[filled]);
      if (!s.ok()) {
        (void)DrainGPUFlushUploads(slot_busy, &pipeline, env,
                                   timing ? &timing->upload_wait_micros
                                          : nullptr);
        return s;
      }
      if (first) {
        smallest->DecodeFrom(key);
        first = false;
      }
      largest->DecodeFrom(key);
    }

    if (timing != nullptr) {
      timing->marshal_pack_micros += env->NowMicros() - pack_start;
    }
    if (filled == 0) {
      break;
    }

    s = EnsureGPUFlushDeviceCapacity(uploaded + filled, uploaded, key_values_d,
                                     &capacity_kv, slot_busy, &pipeline, env,
                                     timing);
    if (!s.ok()) return s;

    if (first_submit_start == 0) {
      first_submit_start = env->NowMicros();
    }
    s = CudaStatus(cudaMemcpyAsync((*key_values_d) + uploaded, staging,
                                   filled * sizeof(GPUKeyValue),
                                   cudaMemcpyHostToDevice,
                                   pipeline.streams[slot]),
                   "cudaMemcpyAsync GPU flush staged upload");
    if (s.ok()) {
      s = CudaStatus(cudaEventRecord(pipeline.ready[slot], pipeline.streams[slot]),
                     "cudaEventRecord GPU flush staged upload");
    }
    if (!s.ok()) {
      (void)DrainGPUFlushUploads(slot_busy, &pipeline, env,
                                 timing ? &timing->upload_wait_micros
                                        : nullptr);
      return s;
    }

    slot_busy[slot] = true;
    uploaded += filled;
    ++chunk_index;
  }

  s = DrainGPUFlushUploads(slot_busy, &pipeline, env,
                           timing ? &timing->upload_wait_micros : nullptr);
  if (!s.ok()) return s;

  s = iter->status();
  if (!s.ok()) return s;

  const uint64_t marshal_end = env->NowMicros();
  *total_num_kv = uploaded;
  if (timing != nullptr) {
    timing->marshal_micros = marshal_end - marshal_start;
    timing->upload_micros = first_submit_start == 0 ? 0 : marshal_end - first_submit_start;
    timing->num_chunks = chunk_index;
    timing->num_kv = uploaded;
    timing->bytes_uploaded = uploaded * sizeof(GPUKeyValue);
    timing->device_capacity_bytes = capacity_kv * sizeof(GPUKeyValue);
    timing->num_data_blocks =
        static_cast<uint64_t>((uploaded + num_kv_data_block - 1) / num_kv_data_block);
    timing->num_index_entries = timing->num_data_blocks;
  }
  return Status::OK();
}

Status WriteOneDeviceBuiltTable(const std::string& dbname, Env* env,
                                const Options& options,
                                TableCache* table_cache,
                                char* all_files_buffer_d, size_t file_index,
                                size_t num_files, FileMetaData* meta,
                                size_t estimate_file_size, size_t data_size,
                                size_t index_size, size_t data_size_last_file,
                                size_t index_size_last_file,
                                uint32_t num_restarts,
                                uint32_t num_restarts_last_data_block,
                                GPUOutputServiceTimingSample* timing) {
  if (timing != nullptr) {
    *timing = GPUOutputServiceTimingSample{};
  }

  meta->file_size = 0;
  const std::string fname = TableFileName(dbname, meta->number);
  WritableFile* file = nullptr;
  Status s = env->NewWritableFile(fname, &file);
  if (!s.ok()) return s;

  auto* builder = new TableBuilder(options, file);
  const bool is_last = (file_index + 1 == num_files);
  const size_t cur_data_size = is_last ? data_size_last_file : data_size;
  const size_t cur_index_size = is_last ? index_size_last_file : index_size;
  const size_t payload_size = cur_data_size + cur_index_size;
  char* current_file_buffer_d = all_files_buffer_d + estimate_file_size * file_index;

  char smallest_key[kGPUInternalKeySize];
  s = CudaStatus(cudaMemcpy(smallest_key, current_file_buffer_d + 3,
                            kGPUInternalKeySize, cudaMemcpyDeviceToHost),
                 "cudaMemcpy smallest key for device-built table");
  if (s.ok()) {
    meta->smallest.DecodeFrom(Slice(smallest_key, kGPUInternalKeySize));
    const uint32_t cur_num_restarts =
        is_last ? num_restarts_last_data_block : num_restarts;
    char largest_key[kGPUInternalKeySize];
    s = CudaStatus(
        cudaMemcpy(largest_key,
                   current_file_buffer_d + cur_data_size - 5 -
                       (cur_num_restarts + 1) * sizeof(uint32_t) - valueSize_ -
                       keySize_ - 8,
                   kGPUInternalKeySize, cudaMemcpyDeviceToHost),
        "cudaMemcpy largest key for device-built table");
    if (s.ok()) {
      meta->largest.DecodeFrom(Slice(largest_key, kGPUInternalKeySize));
    }
  }

  if (s.ok()) {
    auto& pipeline = GetGPUOutputChunkPipeline();
    const size_t chunk_bytes = std::min(
        kGPUCompactionOutputChunkBytes,
        payload_size == 0 ? static_cast<size_t>(1) : payload_size);
    s = pipeline.Ensure(chunk_bytes);
    size_t offset = 0;
    int current = 0;
    size_t current_bytes = std::min(chunk_bytes, payload_size);
    if (s.ok() && current_bytes > 0) {
      s = CudaStatus(cudaMemcpyAsync(pipeline.host_buffers[current],
                                     current_file_buffer_d, current_bytes,
                                     cudaMemcpyDeviceToHost, pipeline.stream),
                     "cudaMemcpyAsync first output chunk");
    }
    if (s.ok()) {
      s = CudaStatus(cudaStreamSynchronize(pipeline.stream),
                     "cudaStreamSynchronize first output chunk");
    }
    offset += current_bytes;
    while (s.ok() && current_bytes > 0) {
      const int next = current ^ 1;
      const size_t next_bytes = std::min(chunk_bytes, payload_size - offset);
      if (next_bytes > 0) {
        s = CudaStatus(cudaMemcpyAsync(pipeline.host_buffers[next],
                                       current_file_buffer_d + offset,
                                       next_bytes, cudaMemcpyDeviceToHost,
                                       pipeline.stream),
                       "cudaMemcpyAsync output chunk");
      }
      const uint64_t write_start = env->NowMicros();
      s = file->Append(Slice(pipeline.host_buffers[current], current_bytes));
      if (timing != nullptr) {
        timing->write_micros += env->NowMicros() - write_start;
      }
      if (!s.ok() || next_bytes == 0) break;
      s = CudaStatus(cudaStreamSynchronize(pipeline.stream),
                     "cudaStreamSynchronize output chunk");
      offset += next_bytes;
      current = next;
      current_bytes = next_bytes;
    }
  }

  if (s.ok()) {
    s = builder->MyFinish(cur_data_size, cur_index_size);
  }
  if (s.ok()) {
    meta->file_size = builder->FileSize();
    assert(meta->file_size > 0);
  }
  delete builder;

  if (s.ok()) s = file->Close();
  delete file;
  file = nullptr;

  if (s.ok()) {
    const uint64_t verify_start = env->NowMicros();
    Iterator* it =
        table_cache->NewIterator(ReadOptions(), meta->number, meta->file_size);
    s = it->status();
    delete it;
    if (timing != nullptr) {
      timing->verify_micros += env->NowMicros() - verify_start;
    }
  }

  if (!s.ok() || meta->file_size == 0) {
    env->DeleteFile(fname);
    return s.ok() ? Status::Corruption("GPU-built table is empty") : s;
  }

  return s;
}

Status WriteSingleGPUFlushTable(
    const std::string& dbname, Env* env, const Options& options,
    TableCache* table_cache, char* data_buffer_d, size_t data_region_size,
    const std::string& index_block_with_trailer, FileMetaData* meta,
    GPUOutputServiceTimingSample* timing) {
  if (timing != nullptr) {
    *timing = GPUOutputServiceTimingSample{};
  }

  meta->file_size = 0;
  const std::string fname = TableFileName(dbname, meta->number);
  WritableFile* file = nullptr;
  Status s = env->NewWritableFile(fname, &file);
  if (!s.ok()) return s;

  auto* builder = new TableBuilder(options, file);

  if (s.ok()) {
    auto& pipeline = GetGPUOutputChunkPipeline();
    const size_t chunk_bytes = std::min(
        GPUFlushOutputChunkBytesRuntime(),
        data_region_size == 0 ? static_cast<size_t>(1) : data_region_size);
    s = pipeline.Ensure(chunk_bytes);
    size_t offset = 0;
    int current = 0;
    size_t current_bytes = std::min(chunk_bytes, data_region_size);
    if (s.ok() && current_bytes > 0) {
      s = CudaStatus(cudaMemcpyAsync(pipeline.host_buffers[current], data_buffer_d,
                                     current_bytes, cudaMemcpyDeviceToHost,
                                     pipeline.stream),
                     "cudaMemcpyAsync first flush data chunk");
    }
    if (s.ok()) {
      s = CudaStatus(cudaStreamSynchronize(pipeline.stream),
                     "cudaStreamSynchronize first flush data chunk");
    }
    offset += current_bytes;
    while (s.ok() && current_bytes > 0) {
      const int next = current ^ 1;
      const size_t next_bytes = std::min(chunk_bytes, data_region_size - offset);
      if (next_bytes > 0) {
        s = CudaStatus(cudaMemcpyAsync(pipeline.host_buffers[next],
                                       data_buffer_d + offset, next_bytes,
                                       cudaMemcpyDeviceToHost,
                                       pipeline.stream),
                       "cudaMemcpyAsync flush data chunk");
      }
      const uint64_t write_start = env->NowMicros();
      s = file->Append(Slice(pipeline.host_buffers[current], current_bytes));
      if (timing != nullptr) {
        timing->write_micros += env->NowMicros() - write_start;
      }
      if (!s.ok() || next_bytes == 0) break;
      s = CudaStatus(cudaStreamSynchronize(pipeline.stream),
                     "cudaStreamSynchronize flush data chunk");
      offset += next_bytes;
      current = next;
      current_bytes = next_bytes;
    }
  }

  if (s.ok() && !index_block_with_trailer.empty()) {
    const uint64_t write_start = env->NowMicros();
    s = file->Append(Slice(index_block_with_trailer));
    if (timing != nullptr) {
      timing->write_micros += env->NowMicros() - write_start;
    }
  }

  if (s.ok()) {
    s = builder->MyFinish(data_region_size, index_block_with_trailer.size());
  }
  if (s.ok()) {
    meta->file_size = builder->FileSize();
    assert(meta->file_size > 0);
  }
  delete builder;

  if (s.ok()) s = file->Close();
  delete file;
  file = nullptr;

  if (s.ok()) {
    const uint64_t verify_start = env->NowMicros();
    Iterator* it =
        table_cache->NewIterator(ReadOptions(), meta->number, meta->file_size);
    s = it->status();
    delete it;
    if (timing != nullptr) {
      timing->verify_micros += env->NowMicros() - verify_start;
    }
  }

  if (!s.ok() || meta->file_size == 0) {
    env->DeleteFile(fname);
    return s.ok() ? Status::Corruption("GPU-built table is empty") : s;
  }

  return s;
}

Status TryBuildTableWithGPUFlush(const std::string& dbname, Env* env,
                                 const Options& options,
                                 TableCache* table_cache, Iterator* iter,
                                 FileMetaData* meta) {
  if (!GPUFlushExplicitlyEnabled()) {
    return Status::NotSupported("GPU flush disabled (set LEVELDB_ENABLE_GPU_FLUSH=1 to enable)");
  }
  if (options.compression != kNoCompression) {
    return Status::NotSupported(
        "GPU flush currently requires kNoCompression SST blocks");
  }
  if (GPUFlushConflictsActive()) {
    return Status::NotSupported(
        "GPU flush skipped: GPU/GC background activity already active");
  }

  GPUFlushTimingSample timing;
  const uint64_t total_start = env->NowMicros();

  uint64_t total_num_kv = 0;
  Status s;
  GPUKeyValue* key_values_d = nullptr;
  s = UploadGPUFlushInputsSinglePass(iter, env, &key_values_d, &total_num_kv,
                                     &meta->smallest, &meta->largest,
                                     &timing);
  if (!s.ok()) {
    if (key_values_d != nullptr) cudaFree(key_values_d);
    return s;
  }
  if (total_num_kv == 0) {
    if (key_values_d != nullptr) cudaFree(key_values_d);
    meta->file_size = 0;
    timing.total_micros = env->NowMicros() - total_start;
    return Status::OK();
  }

  const uint64_t min_kv =
      ParseUint64EnvOrDefault("LEVELDB_GPU_FLUSH_MIN_KV", kGPUFlushDefaultMinKV);
  if (total_num_kv < min_kv) {
    cudaFree(key_values_d);
    return Status::NotSupported("GPU flush skipped: flush too small");
  }
  if (GPUFlushConflictsActive()) {
    cudaFree(key_values_d);
    return Status::NotSupported(
        "GPU flush skipped: background GPU/GC became active");
  }

  s = CheckGPUFlushVRAMBudget(total_num_kv);
  if (!s.ok()) {
    cudaFree(key_values_d);
    return s;
  }

  size_t data_region_size = 0;
  std::vector<GPUFlushBlockPlan> block_plans;
  char* data_buffer_d = nullptr;
  GPUEncodePhaseTiming encode_phase_timing;
  const uint64_t encode_start = env->NowMicros();
  BuildSingleSSTableDataBlocksDevice(key_values_d, total_num_kv, &block_plans,
                                     &data_buffer_d, &data_region_size,
                                     &encode_phase_timing);
  timing.encode_micros = env->NowMicros() - encode_start;
  timing.encode_wait_micros = encode_phase_timing.wait_for_pool_micros;
  timing.encode_setup_micros = encode_phase_timing.setup_micros;
  timing.encode_plan_micros = encode_phase_timing.plan_micros;
  timing.encode_plan_copy_micros = encode_phase_timing.plan_copy_micros;
  timing.encode_data_blocks_micros = encode_phase_timing.data_blocks_micros;
  timing.encode_index_blocks_micros = encode_phase_timing.index_blocks_micros;
  timing.encode_snapshot_micros = encode_phase_timing.snapshot_micros;

  std::string index_block_with_trailer;
  const uint64_t layout_start = env->NowMicros();
  BuildGPUFlushIndexBlock(options, block_plans, &index_block_with_trailer);
  timing.layout_micros = env->NowMicros() - layout_start;

  if (data_buffer_d == nullptr) {
    cudaFree(key_values_d);
    return Status::Corruption("GPU flush did not produce a data buffer");
  }

  GPUOutputServiceTimingSample output_service_timing;
  const uint64_t output_start = env->NowMicros();
  s = WriteSingleGPUFlushTable(dbname, env, options, table_cache, data_buffer_d,
                               data_region_size, index_block_with_trailer,
                               meta, &output_service_timing);
  timing.output_micros = env->NowMicros() - output_start;

  cudaFree(key_values_d);
  cudaFree(data_buffer_d);
  if (!s.ok()) return s;

  timing.total_micros = env->NowMicros() - total_start;
  timing.bytes_written = meta->file_size;
  RecordGPUFlushTiming(timing);
  RecordGPUFlushOutputServiceTiming(output_service_timing.write_micros,
                                    output_service_timing.sync_micros,
                                    output_service_timing.verify_micros);
  return Status::OK();
}

#endif  // defined(LEVELDB_USE_CUDA)

Status WriteOneCompactionTable(const std::string& dbname, Env* env,
                               const Options& options,
                               TableCache* table_cache, char* all_files_buffer,
                               size_t file_index, size_t num_files,
                               FileMetaData* meta,
                               size_t estimate_file_size, size_t data_size,
                               size_t index_size, size_t data_size_last_file,
                               size_t index_size_last_file,
                               uint32_t num_restarts,
                               uint32_t num_restarts_last_data_block) {
  uint64_t write_micros = 0;
  uint64_t sync_micros = 0;
  uint64_t verify_micros = 0;

  meta->file_size = 0;
  const std::string fname = TableFileName(dbname, meta->number);
  WritableFile* file = nullptr;
  Status s = env->NewWritableFile(fname, &file);
  if (!s.ok()) return s;

  auto* builder = new TableBuilder(options, file);
  char* current_file_buffer = all_files_buffer + estimate_file_size * file_index;
  const bool is_last = (file_index + 1 == num_files);
  const size_t cur_data_size = is_last ? data_size_last_file : data_size;
  const size_t cur_index_size = is_last ? index_size_last_file : index_size;

  meta->smallest.DecodeFrom(Slice(current_file_buffer + 3, keySize_ + 8));
  const uint32_t cur_num_restarts =
      is_last ? num_restarts_last_data_block : num_restarts;
  meta->largest.DecodeFrom(
      Slice(current_file_buffer + cur_data_size - 5 -
                (cur_num_restarts + 1) * sizeof(uint32_t) - valueSize_ -
                keySize_ - 8,
            keySize_ + 8));

  const uint64_t write_start = env->NowMicros();
  s = file->Append(Slice(current_file_buffer, cur_data_size + cur_index_size));
  if (s.ok()) {
    s = builder->MyFinish(cur_data_size, cur_index_size);
  }
  write_micros = env->NowMicros() - write_start;
  if (s.ok()) {
    meta->file_size = builder->FileSize();
    assert(meta->file_size > 0);
  }
  delete builder;

  if (s.ok()) s = file->Close();
  delete file;
  file = nullptr;

  if (s.ok()) {
    const uint64_t verify_start = env->NowMicros();
    Iterator* it =
        table_cache->NewIterator(ReadOptions(), meta->number, meta->file_size);
    s = it->status();
    delete it;
    verify_micros = env->NowMicros() - verify_start;
  }

  if (!s.ok() || meta->file_size == 0) {
    env->DeleteFile(fname);
    return s.ok() ? Status::Corruption("GPU-built table is empty") : s;
  }

  RecordGPUCompactionOutputServiceTiming(write_micros, sync_micros,
                                         verify_micros);
  return s;
}

}  // namespace

Status BuildTable(const std::string& dbname, Env* env, const Options& options,
                  TableCache* table_cache, Iterator* iter, FileMetaData* meta) {
  const uint64_t total_start = env->NowMicros();
  uint64_t sync_micros = 0;
  uint64_t verify_micros = 0;
  Status s;

  meta->file_size = 0;
  iter->SeekToFirst();
  if (!iter->Valid()) {
    return iter->status();
  }

#if defined(LEVELDB_USE_CUDA)
  if (GPUFlushExplicitlyEnabled()) {
    Status gpu_status =
        TryBuildTableWithGPUFlush(dbname, env, options, table_cache, iter, meta);
    if (gpu_status.ok()) {
      verify_micros = 0;
      RecordL0FlushTiming(env->NowMicros() - total_start, sync_micros,
                          verify_micros, meta->file_size);
      return Status::OK();
    }

    RecordGPUFlushFallback();
    Log(options.info_log, "GPU flush fallback for table #%llu: %s",
        static_cast<unsigned long long>(meta->number),
        gpu_status.ToString().c_str());
  }
#endif

  s = BuildTableOnCPU(dbname, env, options, table_cache, iter, meta,
                      &verify_micros);

  if (s.ok() && meta->file_size > 0) {
    RecordL0FlushTiming(env->NowMicros() - total_start, sync_micros,
                        verify_micros, meta->file_size);
  }
  return s;
}

Status BuildTableForCompaction(const std::string& dbname, Env* env,
                               const Options& options, TableCache* table_cache,
                               char* all_files_buffer,
                               std::vector<FileMetaData>& metas,
                               size_t estimate_file_size, size_t data_size,
                               size_t index_size, size_t data_size_last_file,
                               size_t index_size_last_file,
                               uint32_t num_restarts,
                               uint32_t num_restarts_last_data_block) {
  assert(all_files_buffer != nullptr);
  const size_t num_files = metas.size();
  if (num_files == 0) return Status::OK();

  struct AsyncWriteResult {
    size_t file_index;
    Status status;
  };

  std::deque<std::future<AsyncWriteResult>> in_flight;
  auto launch_write = [&](size_t file_index) {
    return std::async(std::launch::async,
                      [&, file_index]() -> AsyncWriteResult {
                        return AsyncWriteResult{
                            file_index,
                            WriteOneCompactionTable(
                                dbname, env, options, table_cache,
                                all_files_buffer, file_index, num_files,
                                &metas[file_index], estimate_file_size,
                                data_size, index_size, data_size_last_file,
                                index_size_last_file, num_restarts,
                                num_restarts_last_data_block)};
                      });
  };

  Status first_error;
  for (size_t i = 0; i < num_files; ++i) {
    in_flight.emplace_back(launch_write(i));
    if (in_flight.size() >= kGPUCompactionWriteParallelism) {
      AsyncWriteResult result = in_flight.front().get();
      in_flight.pop_front();
      if (first_error.ok() && !result.status.ok()) {
        first_error = result.status;
      }
    }
  }

  while (!in_flight.empty()) {
    AsyncWriteResult result = in_flight.front().get();
    in_flight.pop_front();
    if (first_error.ok() && !result.status.ok()) {
      first_error = result.status;
    }
  }

  return first_error;
}

Status BuildTableForCompactionDevicePipeline(
    const std::string& dbname, Env* env, const Options& options,
    TableCache* table_cache, char* all_files_buffer_d,
    std::vector<FileMetaData>& metas, size_t estimate_file_size,
    size_t data_size, size_t index_size, size_t data_size_last_file,
    size_t index_size_last_file, uint32_t num_restarts,
    uint32_t num_restarts_last_data_block) {
#if !defined(LEVELDB_USE_CUDA)
  (void)dbname;
  (void)env;
  (void)options;
  (void)table_cache;
  (void)all_files_buffer_d;
  (void)metas;
  (void)estimate_file_size;
  (void)data_size;
  (void)index_size;
  (void)data_size_last_file;
  (void)index_size_last_file;
  (void)num_restarts;
  (void)num_restarts_last_data_block;
  return Status::NotSupported("CUDA support is not enabled");
#else
  assert(all_files_buffer_d != nullptr);
  const size_t num_files = metas.size();
  if (num_files == 0) return Status::OK();

  struct AsyncWriteResult {
    size_t file_index;
    Status status;
  };

  auto write_one = [&](size_t file_index) -> AsyncWriteResult {
    GPUOutputServiceTimingSample output_timing;
    Status s = WriteOneDeviceBuiltTable(
        dbname, env, options, table_cache, all_files_buffer_d, file_index,
        num_files, &metas[file_index], estimate_file_size, data_size,
        index_size, data_size_last_file, index_size_last_file, num_restarts,
        num_restarts_last_data_block, &output_timing);
    if (s.ok()) {
      RecordGPUCompactionOutputServiceTiming(output_timing.write_micros,
                                             output_timing.sync_micros,
                                             output_timing.verify_micros);
    }
    return {file_index, s};
  };

  std::deque<std::future<AsyncWriteResult>> in_flight;
  Status first_error;
  for (size_t i = 0; i < num_files; ++i) {
    in_flight.emplace_back(std::async(std::launch::async, write_one, i));
    if (in_flight.size() >= kGPUCompactionWriteParallelism) {
      AsyncWriteResult result = in_flight.front().get();
      in_flight.pop_front();
      if (first_error.ok() && !result.status.ok()) {
        first_error = result.status;
      }
    }
  }
  while (!in_flight.empty()) {
    AsyncWriteResult result = in_flight.front().get();
    in_flight.pop_front();
    if (first_error.ok() && !result.status.ok()) {
      first_error = result.status;
    }
  }
  return first_error;
#endif
}

}  // namespace leveldb
