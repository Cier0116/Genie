#include "db/db_impl.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <future>
#include <mutex>
#include <limits>
#include <set>
#include <string>
#include <thread>
#include <vector>

#if defined(LEVELDB_USE_CUDA)
#include <cuda_runtime.h>
#endif

#include "db/builder.h"
#include "db/cuda/gpu_decoder.cuh"
#include "db/cuda/gpu_encoder.cuh"
#include "db/cuda/gpu_sort.cuh"
#if defined(LEVELDB_USE_CUDA)
#include "db/cuda/gpu_gc.cuh"
#endif
#include "db/db_iter.h"
#include "db/dbformat.h"
#include "db/core_timing_stats.h"
#include "db/filename.h"
#include "db/log_reader.h"
#include "db/log_writer.h"
#include "db/memtable.h"
#include "db/table_cache.h"
#include "db/version_set.h"
#include "db/write_batch_internal.h"
#include "leveldb/db.h"
#include "leveldb/env.h"
#include "leveldb/status.h"
#include "leveldb/table.h"
#include "leveldb/table_builder.h"
#include "port/port.h"
#include "table/block.h"
#include "table/merger.h"
#include "table/two_level_iterator.h"
#include "util/coding.h"
#include "util/logging.h"
#include "util/mutexlock.h"

namespace leveldb {

namespace {

constexpr size_t kDefaultSeparatedValueCacheMB = 1024;
constexpr size_t kDefaultSeparatedValueCacheMaxValueLen = 4096;
constexpr size_t kThreadLocalSeparatedValueCacheSlots = 512;

size_t ParseSizeEnvOrDefault(const char* name, size_t default_value) {
  const char* raw = std::getenv(name);
  if (raw == nullptr || *raw == '\0') return default_value;
  char* end = nullptr;
  unsigned long long parsed = std::strtoull(raw, &end, 10);
  if (end == raw || (end != nullptr && *end != '\0')) return default_value;
  return static_cast<size_t>(parsed);
}

inline uint64_t MixHandle(uint64_t x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ULL;
  x ^= x >> 33;
  return x;
}

struct ThreadLocalSeparatedValueCacheEntry {
  uint64_t handle = 0;
  uint32_t value_len = 0;
  std::string value;
};

using ThreadLocalSeparatedValueCache =
    std::array<ThreadLocalSeparatedValueCacheEntry,
               kThreadLocalSeparatedValueCacheSlots>;

ThreadLocalSeparatedValueCache& GetThreadLocalSeparatedValueCache() {
  static thread_local ThreadLocalSeparatedValueCache cache;
  return cache;
}

inline size_t ThreadLocalSeparatedValueCacheIndex(uint64_t handle) {
  return static_cast<size_t>(MixHandle(handle)) &
         (kThreadLocalSeparatedValueCacheSlots - 1);
}

}  // namespace

namespace {

#if defined(LEVELDB_USE_CUDA)
using PackedValueSegmentRecords = GPUGCSegmentPackResult;
#else
struct PackedValueSegmentRecords {
  std::string packed_records;
  const char* packed_records_view = nullptr;
  size_t packed_records_view_size = 0;
  std::vector<uint64_t> source_slots;
  std::vector<uint64_t> output_offsets;

  void Clear() {
    packed_records.clear();
    packed_records_view = nullptr;
    packed_records_view_size = 0;
    source_slots.clear();
    output_offsets.clear();
  }

  Slice PackedRecordsSlice() const {
    if (packed_records_view != nullptr) {
      return Slice(packed_records_view, packed_records_view_size);
    }
    return Slice(packed_records);
  }

  size_t PackedRecordsSize() const {
    return packed_records_view != nullptr ? packed_records_view_size
                                          : packed_records.size();
  }
};
#endif

struct CPUGCSegmentPackTiming {
  uint64_t total_micros = 0;
  uint64_t live_slots = 0;
  uint64_t packed_bytes = 0;
};

struct ValueSegmentFooterEntryMeta {
  uint64_t root = 0;
  uint32_t key_len = 0;
  uint32_t value_len = 0;
};

struct LogicalLiveDataStats {
  uint64_t entries = 0;
  uint64_t key_bytes = 0;
  uint64_t value_bytes = 0;

  uint64_t LogicalBytes() const { return key_bytes + value_bytes; }
};

class WriteBatchLogicalBytesCounter : public WriteBatch::Handler {
 public:
  uint64_t bytes = 0;

  void Put(const Slice& key, const Slice& value) override {
    bytes += key.size();
    bytes += value.size();
  }

  void Delete(const Slice& key) override { bytes += key.size(); }
};

double SafeRatio(uint64_t numerator, uint64_t denominator) {
  if (denominator == 0) return 0.0;
  return static_cast<double>(numerator) / static_cast<double>(denominator);
}

Status CountLogicalUserBytesInWriteBatch(const WriteBatch* batch,
                                         uint64_t* bytes) {
  if (bytes == nullptr) {
    return Status::InvalidArgument("null logical-byte counter");
  }
  WriteBatchLogicalBytesCounter counter;
  Status s = batch->Iterate(&counter);
  if (s.ok()) {
    *bytes = counter.bytes;
  }
  return s;
}

Status ScanLogicalLiveUserData(DBImpl* db, LogicalLiveDataStats* stats) {
  if (stats == nullptr) {
    return Status::InvalidArgument("null logical-live-data stats");
  }
  *stats = LogicalLiveDataStats();

  Iterator* iter = db->TEST_NewInternalIterator();
  std::string current_user_key;
  bool have_current_user_key = false;

  for (iter->SeekToFirst(); iter->Valid(); iter->Next()) {
    ParsedInternalKey ikey;
    if (!ParseInternalKey(iter->key(), &ikey)) {
      const Status s = Status::Corruption("corrupted internal key in live logical scan");
      delete iter;
      return s;
    }

    if (have_current_user_key &&
        ikey.user_key.compare(Slice(current_user_key)) == 0) {
      continue;
    }

    current_user_key.assign(ikey.user_key.data(), ikey.user_key.size());
    have_current_user_key = true;

    if (ikey.type == kTypeDeletion) {
      continue;
    }

    stats->entries += 1;
    stats->key_bytes += ikey.user_key.size();

    uint32_t separated_value_len = 0;
    if (DecodeValueRef(iter->value(), nullptr, &separated_value_len)) {
      stats->value_bytes += separated_value_len;
    } else {
      stats->value_bytes += iter->value().size();
    }
  }

  const Status s = iter->status();
  delete iter;
  return s;
}

Status BuildValueSegmentFooterV2(const std::vector<uint64_t>& offsets,
                                 const std::vector<uint64_t>& roots,
                                 const std::vector<uint32_t>& key_sizes,
                                 const std::vector<uint32_t>& value_sizes,
                                 uint64_t payload_bytes,
                                 std::string* footer) {
  if (footer == nullptr) {
    return Status::InvalidArgument("null value segment footer buffer");
  }
  if (offsets.size() != roots.size() || offsets.size() != key_sizes.size() ||
      offsets.size() != value_sizes.size()) {
    return Status::InvalidArgument("mismatched value segment footer arrays");
  }

  footer->clear();
  const uint64_t index_offset = payload_bytes;
  const uint64_t meta_offset =
      index_offset + offsets.size() * sizeof(uint64_t);
  footer->reserve(offsets.size() * sizeof(uint64_t) +
                  offsets.size() * kValueSegmentEntryMetaSize +
                  kValueSegmentFooterTrailerV2Size);

  for (uint64_t off : offsets) {
    char buf[sizeof(uint64_t)];
    EncodeFixed64(buf, off);
    footer->append(buf, sizeof(buf));
  }
  for (size_t i = 0; i < offsets.size(); ++i) {
    char meta[kValueSegmentEntryMetaSize];
    EncodeFixed64(meta, roots[i]);
    EncodeFixed32(meta + 8, key_sizes[i]);
    EncodeFixed32(meta + 12, value_sizes[i]);
    footer->append(meta, sizeof(meta));
  }
  char trailer[kValueSegmentFooterTrailerV2Size];
  EncodeFixed64(trailer, index_offset);
  EncodeFixed64(trailer + 8, meta_offset);
  EncodeFixed32(trailer + 16, static_cast<uint32_t>(offsets.size()));
  EncodeFixed32(trailer + 20, kValueSegmentFooterMagicV2);
  footer->append(trailer, sizeof(trailer));
  return Status::OK();
}

struct GCReadBuffer {
#if defined(LEVELDB_USE_CUDA)
  char* data = nullptr;
  size_t capacity = 0;

  ~GCReadBuffer() {
    if (data != nullptr) {
      cudaFreeHost(data);
    }
  }

  Status Ensure(size_t needed) {
    if (capacity >= needed) return Status::OK();
    if (data != nullptr) {
      cudaError_t free_error = cudaFreeHost(data);
      if (free_error != cudaSuccess) {
        return Status::IOError("cudaFreeHost GC read buffer",
                               cudaGetErrorString(free_error));
      }
      data = nullptr;
      capacity = 0;
    }
    cudaError_t alloc_error = cudaMallocHost(reinterpret_cast<void**>(&data),
                                             std::max<size_t>(needed, 1));
    if (alloc_error != cudaSuccess) {
      return Status::IOError("cudaMallocHost GC read buffer",
                             cudaGetErrorString(alloc_error));
    }
    capacity = std::max<size_t>(needed, 1);
    return Status::OK();
  }
#else
  std::string storage;
  char* data = nullptr;

  Status Ensure(size_t needed) {
    storage.resize(needed);
    data = needed == 0 ? nullptr : &storage[0];
    return Status::OK();
  }
#endif
};

struct GCSegmentPrefetchSlot {
  GCReadBuffer buffer;
  uint64_t segment_number = 0;
  uint64_t payload_bytes = 0;
  Status status = Status::OK();
  bool ready = false;
};

struct GCSegmentPrefetchState {
  std::mutex mu;
  std::future<Status> future;
  int inflight_slot = -1;
  GCSegmentPrefetchSlot slots[2];
};

GCSegmentPrefetchState g_gc_prefetch_state;
std::atomic<bool> g_gc_prefetch_shutdown{false};

constexpr uint32_t kGCPrefetchConflictMask =
    kBackgroundActivityCompaction | kBackgroundActivityGPUCompaction;

inline bool GCPrefetchConflictsActive() {
  return (GetBackgroundActivityMask() & kGCPrefetchConflictMask) != 0;
}

struct GCActivityOverlapTracker {
  Env* env = nullptr;
  GCTimingSample* timing = nullptr;
  uint64_t last_micros = 0;

  GCActivityOverlapTracker(Env* env_in, GCTimingSample* timing_in)
      : env(env_in), timing(timing_in), last_micros(env_in->NowMicros()) {}

  void Sample() {
    const uint64_t now = env->NowMicros();
    if (now <= last_micros || timing == nullptr) {
      last_micros = now;
      return;
    }
    const uint64_t delta = now - last_micros;
    timing->active_wall_micros += delta;
    const uint32_t mask = GetBackgroundActivityMask();
    if (mask & kBackgroundActivityFlush) {
      timing->overlap_flush_micros += delta;
    }
    if (mask & kBackgroundActivityCompaction) {
      timing->overlap_compaction_micros += delta;
    }
    if (mask & kBackgroundActivityGPUCompaction) {
      timing->overlap_gpu_compaction_micros += delta;
    }
    last_micros = now;
  }
};

template <typename SegmentMap>
uint64_t PickBestGCVictimLocked(const SegmentMap& segments, double threshold,
                                uint64_t exclude, double* best_ratio_out) {
  uint64_t victim_number = 0;
  double best_ratio = threshold;
  for (const auto& entry : segments) {
    const auto& meta = entry.second;
    if (entry.first == exclude || !meta.sealed) continue;
    const uint64_t total = meta.live.size();
    if (total == 0) continue;
    const double ratio = static_cast<double>(meta.dead_slots) /
                         static_cast<double>(total);
    if (ratio >= best_ratio) {
      best_ratio = ratio;
      victim_number = entry.first;
    }
  }
  if (best_ratio_out != nullptr) {
    *best_ratio_out = best_ratio;
  }
  return victim_number;
}

void FinalizeCompletedGCPrefetchLocked(GCSegmentPrefetchState* state) {
  if (state->inflight_slot >= 0 && state->future.valid() &&
      state->future.wait_for(std::chrono::seconds(0)) ==
          std::future_status::ready) {
    state->future.wait();
    state->future = std::future<Status>();
    state->inflight_slot = -1;
  }
}

Status TryConsumeGCPrefetch(uint64_t segment_number, uint64_t payload_bytes,
                            bool allow_wait, Slice* payload, int* slot_index,
                            uint64_t* wait_micros,
                            bool* wait_suppressed_busy) {
  if (payload == nullptr || slot_index == nullptr) {
    return Status::InvalidArgument("null GC prefetch consume output");
  }
  *payload = Slice();
  *slot_index = -1;
  if (wait_micros != nullptr) *wait_micros = 0;
  if (wait_suppressed_busy != nullptr) *wait_suppressed_busy = false;

  GCSegmentPrefetchState& state = g_gc_prefetch_state;
  bool should_wait = false;
  {
    std::lock_guard<std::mutex> lg(state.mu);
    FinalizeCompletedGCPrefetchLocked(&state);
    for (int i = 0; i < 2; ++i) {
      const GCSegmentPrefetchSlot& slot = state.slots[i];
      if (slot.ready && slot.segment_number == segment_number &&
          slot.payload_bytes == payload_bytes) {
        *payload = Slice(slot.buffer.data, static_cast<size_t>(slot.payload_bytes));
        *slot_index = i;
        return Status::OK();
      }
    }
    if (state.inflight_slot >= 0) {
      const GCSegmentPrefetchSlot& slot = state.slots[state.inflight_slot];
      if (slot.segment_number == segment_number &&
          slot.payload_bytes == payload_bytes && state.future.valid()) {
        should_wait = allow_wait;
        if (!allow_wait && wait_suppressed_busy != nullptr) {
          *wait_suppressed_busy = true;
        }
      }
    }
  }

  if (should_wait) {
    const uint64_t wait_start = Env::Default()->NowMicros();
    constexpr auto kPrefetchPoll = std::chrono::milliseconds(25);
    constexpr auto kPrefetchMaxWait = std::chrono::seconds(2);
    while (state.future.valid()) {
      const auto wait_status = state.future.wait_for(kPrefetchPoll);
      if (wait_status == std::future_status::ready) {
        break;
      }
      if (wait_status == std::future_status::timeout) {
        const uint64_t waited = Env::Default()->NowMicros() - wait_start;
        if (waited >= static_cast<uint64_t>(
                          std::chrono::duration_cast<std::chrono::microseconds>(
                              kPrefetchMaxWait)
                              .count())) {
          break;
        }
      }
    }
    if (wait_micros != nullptr) {
      *wait_micros += Env::Default()->NowMicros() - wait_start;
    }
  }

  {
    std::lock_guard<std::mutex> lg(state.mu);
    FinalizeCompletedGCPrefetchLocked(&state);
    for (int i = 0; i < 2; ++i) {
      const GCSegmentPrefetchSlot& slot = state.slots[i];
      if (slot.ready && slot.segment_number == segment_number &&
          slot.payload_bytes == payload_bytes) {
        if (!slot.status.ok()) return slot.status;
        *payload = Slice(slot.buffer.data, static_cast<size_t>(slot.payload_bytes));
        *slot_index = i;
        return Status::OK();
      }
    }
  }
  return Status::NotFound("GC prefetch miss");
}


void DrainGCSegmentPrefetch() {
  GCSegmentPrefetchState& state = g_gc_prefetch_state;
  g_gc_prefetch_shutdown.store(true, std::memory_order_release);
  if (state.future.valid()) {
    state.future.wait();
  }
  std::lock_guard<std::mutex> lg(state.mu);
  FinalizeCompletedGCPrefetchLocked(&state);
}

bool StartGCSegmentPrefetch(ValueLogReader* reader, uint64_t segment_number,
                            uint64_t payload_bytes, int reserved_slot,
                            bool* skipped_due_to_busy) {
  if (skipped_due_to_busy != nullptr) *skipped_due_to_busy = false;
  if (reader == nullptr || segment_number == 0 || payload_bytes == 0) return false;
  if (g_gc_prefetch_shutdown.load(std::memory_order_acquire) ||
      GCPrefetchConflictsActive()) {
    if (skipped_due_to_busy != nullptr) *skipped_due_to_busy = true;
    return false;
  }
  GCSegmentPrefetchState& state = g_gc_prefetch_state;
  int launch_slot = -1;
  {
    std::lock_guard<std::mutex> lg(state.mu);
    FinalizeCompletedGCPrefetchLocked(&state);
    for (int i = 0; i < 2; ++i) {
      const GCSegmentPrefetchSlot& slot = state.slots[i];
      if ((slot.ready || state.inflight_slot == i) &&
          slot.segment_number == segment_number &&
          slot.payload_bytes == payload_bytes) {
        return false;
      }
    }
    for (int i = 0; i < 2; ++i) {
      if (i == reserved_slot || i == state.inflight_slot) continue;
      launch_slot = i;
      break;
    }
    if (launch_slot < 0) return false;
    GCSegmentPrefetchSlot& slot = state.slots[launch_slot];
    slot.ready = false;
    slot.segment_number = segment_number;
    slot.payload_bytes = payload_bytes;
    slot.status = Status::OK();
    state.inflight_slot = launch_slot;
    state.future = std::async(std::launch::async,
                              [reader, segment_number, payload_bytes,
                               launch_slot]() -> Status {
      GCSegmentPrefetchState& shared = g_gc_prefetch_state;
      Slice payload;
      Status s;
      {
        GCSegmentPrefetchSlot& worker_slot = shared.slots[launch_slot];
        s = worker_slot.buffer.Ensure(static_cast<size_t>(payload_bytes));
        if (s.ok()) {
          s = reader->ReadExactRangeSequential(
              segment_number, 0, static_cast<size_t>(payload_bytes),
              worker_slot.buffer.data, &payload, &g_gc_prefetch_shutdown);
        }
      }
      std::lock_guard<std::mutex> finish_lock(shared.mu);
      GCSegmentPrefetchSlot& worker_slot = shared.slots[launch_slot];
      worker_slot.status = s;
      worker_slot.ready = s.ok();
      if (shared.inflight_slot == launch_slot) {
        shared.inflight_slot = -1;
      }
      return s;
    });
  }
  return true;
}


Status PackLiveSegmentRecordsCPU(const Slice& payload,
                                 const std::vector<uint64_t>& offsets,
                                 const std::vector<uint8_t>& live,
                                 PackedValueSegmentRecords* result,
                                 CPUGCSegmentPackTiming* timing) {
  const uint64_t pack_start_micros = Env::Default()->NowMicros();
  result->Clear();

  if (offsets.size() != live.size()) {
    return Status::Corruption("segment offset/live mismatch");
  }

  const uint64_t payload_bytes = payload.size();
  size_t live_count = 0;
  for (uint8_t flag : live) {
    if (flag != 0) ++live_count;
  }

  result->source_slots.reserve(live_count);
  result->output_offsets.reserve(live_count);
  result->packed_records.reserve(payload.size());

  for (size_t slot = 0; slot < offsets.size(); ++slot) {
    if (!live[slot]) continue;
    const uint64_t begin = offsets[slot];
    const uint64_t end = (slot + 1 < offsets.size()) ? offsets[slot + 1]
                                                     : payload_bytes;
    if (begin > end || end > payload_bytes) {
      return Status::Corruption("invalid segment record range");
    }
    result->source_slots.push_back(slot);
    result->output_offsets.push_back(result->packed_records.size());
    result->packed_records.append(payload.data() + begin,
                                  static_cast<size_t>(end - begin));
  }

  if (timing != nullptr) {
    timing->total_micros = Env::Default()->NowMicros() - pack_start_micros;
    timing->live_slots = live_count;
    timing->packed_bytes = result->PackedRecordsSize();
  }
  return Status::OK();
}

}  // namespace

const int kNumNonTableCacheFiles = 10;

// Information kept for every waiting writer
struct DBImpl::Writer {
  explicit Writer(port::Mutex* mu)
      : batch(nullptr), sync(false), done(false), cv(mu) {}

  Status status;
  WriteBatch* batch;
  bool sync;
  bool done;
  port::CondVar cv;
};

struct DBImpl::CompactionState {
  // Files produced by compaction
  struct Output {
    uint64_t number;
    uint64_t file_size;
    InternalKey smallest, largest;
  };

  Output* current_output() { return &outputs[outputs.size() - 1]; }

  explicit CompactionState(Compaction* c)
      : compaction(c),
        smallest_snapshot(0),
        outfile(nullptr),
        builder(nullptr),
        total_bytes(0) {}

  Compaction* const compaction;

  // Sequence numbers < smallest_snapshot are not significant since we
  // will never have to service a snapshot below smallest_snapshot.
  // Therefore if we have seen a sequence number S <= smallest_snapshot,
  // we can drop all entries for the same key with sequence numbers < S.
  SequenceNumber smallest_snapshot;

  std::vector<Output> outputs;

  // State kept for output being generated
  WritableFile* outfile;
  TableBuilder* builder;
  std::vector<uint64_t> dead_value_roots;

  uint64_t total_bytes;
};

static uint32_t RestartCountForEntries(size_t num_entries) {
  if (num_entries == 0) return 1;
  return static_cast<uint32_t>((num_entries + BlockRestartInterval - 1) /
                               BlockRestartInterval);
}

static void PrepareGPUCompactionLayout(size_t total_num_kv,
                                       size_t target_file_size,
                                       std::vector<SSTableInfo>* infos) {
  infos->clear();
  if (total_num_kv == 0) return;

  const uint32_t full_block_restarts = RestartCountForEntries(num_kv_data_block);
  const size_t full_data_block_size =
      key_value_size * num_kv_data_block +
      (full_block_restarts + 1) * sizeof(uint32_t) + 5;
  const size_t per_data_block_index_bytes = size_index_entry + sizeof(uint32_t);

  size_t max_num_data_block_per_file = 1;
  if (target_file_size > full_data_block_size) {
    const size_t per_block_total =
        full_data_block_size + per_data_block_index_bytes;
    max_num_data_block_per_file = std::max<size_t>(
        1, (target_file_size - (sizeof(uint32_t) + 5)) / per_block_total);
  }

  const size_t max_num_kv_per_file =
      max_num_data_block_per_file * num_kv_data_block;

  size_t remaining = total_num_kv;
  while (remaining >= max_num_kv_per_file) {
    infos->push_back({max_num_data_block_per_file, full_block_restarts,
                      max_num_kv_per_file, 0});
    remaining -= max_num_kv_per_file;
  }
  if (remaining > 0) {
    size_t num_data_block = remaining / num_kv_data_block;
    size_t num_kv_last_data_block = remaining % num_kv_data_block;
    uint32_t num_restarts_last_data_block = full_block_restarts;
    if (num_kv_last_data_block > 0) {
      ++num_data_block;
      num_restarts_last_data_block =
          RestartCountForEntries(num_kv_last_data_block);
    }
    infos->push_back({num_data_block, num_restarts_last_data_block, remaining,
                      num_kv_last_data_block});
  }
}

// Fix user-supplied options to be reasonable
template <class T, class V>
static void ClipToRange(T* ptr, V minvalue, V maxvalue) {
  if (static_cast<V>(*ptr) > maxvalue) *ptr = maxvalue;
  if (static_cast<V>(*ptr) < minvalue) *ptr = minvalue;
}
Options SanitizeOptions(const std::string& dbname,
                        const InternalKeyComparator* icmp,
                        const InternalFilterPolicy* ipolicy,
                        const Options& src) {
  Options result = src;
  result.comparator = icmp;
  result.filter_policy = (src.filter_policy != nullptr) ? ipolicy : nullptr;
  ClipToRange(&result.max_open_files, 64 + kNumNonTableCacheFiles, 50000);
  ClipToRange(&result.write_buffer_size, 64 << 10, 1 << 30);
  ClipToRange(&result.max_file_size, 1 << 20, 1 << 30);
  ClipToRange(&result.block_size, 1 << 10, 4 << 20);
  ClipToRange(&result.internal_read_threads, 1, 128);
  if (result.info_log == nullptr) {
    // Open a log file in the same directory as the db
    src.env->CreateDir(dbname);  // In case it does not exist
    src.env->RenameFile(InfoLogFileName(dbname), OldInfoLogFileName(dbname));
    Status s = src.env->NewLogger(InfoLogFileName(dbname), &result.info_log);
    if (!s.ok()) {
      // No place suitable for logging
      result.info_log = nullptr;
    }
  }
  if (result.block_cache == nullptr) {
    result.block_cache = NewLRUCache(8 << 20);
  }
  return result;
}

static int TableCacheSize(const Options& sanitized_options) {
  // Reserve ten files or so for other uses and give the rest to TableCache.
  return sanitized_options.max_open_files - kNumNonTableCacheFiles;
}

DBImpl::DBImpl(const Options& raw_options, const std::string& dbname)
    : env_(raw_options.env),
      internal_comparator_(raw_options.comparator),
      internal_filter_policy_(raw_options.filter_policy),
      options_(SanitizeOptions(dbname, &internal_comparator_,
                               &internal_filter_policy_, raw_options)),
      owns_info_log_(options_.info_log != raw_options.info_log),
      owns_cache_(options_.block_cache != raw_options.block_cache),
      owns_separated_value_cache_(ParseSizeEnvOrDefault("LEVELDB_SEP_VALUE_CACHE_MB",
                                                        kDefaultSeparatedValueCacheMB) > 0),
      dbname_(dbname),
      table_cache_(new TableCache(dbname_, options_, TableCacheSize(options_))),
      db_lock_(nullptr),
      shutting_down_(false),
      background_work_finished_signal_(&mutex_),
      mem_(nullptr),
      imm_(nullptr),
      has_imm_(false),
      logfile_(nullptr),
      logfile_number_(0),
      log_(nullptr),
      seed_(0),
      tmp_batch_(new WriteBatch),
      background_flush_scheduled_(false),
      background_compaction_scheduled_(false),
      background_gc_scheduled_(false),
      background_gc_running_(false),
      manual_compaction_(nullptr),
      versions_(new VersionSet(dbname_, &options_, table_cache_,
                               &internal_comparator_)),
      vlog_reader_(new ValueLogReader(env_, dbname_, 128)) {
  const size_t cache_mb = ParseSizeEnvOrDefault("LEVELDB_SEP_VALUE_CACHE_MB",
                                                kDefaultSeparatedValueCacheMB);
  if (cache_mb > 0) {
    separated_value_cache_ = NewLRUCache(cache_mb << 20);
  }
  separated_value_cache_max_value_len_ =
      ParseSizeEnvOrDefault("LEVELDB_SEP_VALUE_CACHE_MAX_VALUE",
                            kDefaultSeparatedValueCacheMaxValueLen);
  g_gc_prefetch_shutdown.store(false, std::memory_order_release);
  StartAsyncReadWorkers();
}

DBImpl::~DBImpl() {
  StopAsyncReadWorkers();
  // Publish shutdown intent *before* competing for mutex_. Otherwise an active
  // background GC/compaction thread may keep reacquiring mutex_, observe
  // shutting_down_=false, and reschedule itself indefinitely while the
  // destructor is still blocked trying to announce shutdown.
  shutting_down_.store(true, std::memory_order_release);
  g_gc_prefetch_shutdown.store(true, std::memory_order_release);

  // Wait for background work to finish.
  mutex_.Lock();
  Log(options_.info_log,
      "DBImpl shutdown begin: compaction=%d flush=%d gc=%d gc_running=%d",
      background_compaction_scheduled_, background_flush_scheduled_,
      background_gc_scheduled_, background_gc_running_);
  while (background_compaction_scheduled_ || background_flush_scheduled_ ||
         background_gc_scheduled_) {
    background_work_finished_signal_.Wait();
    Log(options_.info_log,
        "DBImpl shutdown wake: compaction=%d flush=%d gc=%d gc_running=%d",
        background_compaction_scheduled_, background_flush_scheduled_,
        background_gc_scheduled_, background_gc_running_);
  }
  Log(options_.info_log,
      "DBImpl shutdown ready: compaction=%d flush=%d gc=%d gc_running=%d",
      background_compaction_scheduled_, background_flush_scheduled_,
      background_gc_scheduled_, background_gc_running_);
  mutex_.Unlock();

  if (db_lock_ != nullptr) {
    env_->UnlockFile(db_lock_);
  }

  Log(options_.info_log, "DBImpl shutdown drain prefetch begin");
  DrainGCSegmentPrefetch();
  Log(options_.info_log, "DBImpl shutdown drain prefetch done");

  bool remove_empty_active_vlog = false;
  uint64_t empty_active_vlog_number = 0;
  {
    MutexLock l(&mutex_);
    if (vlogfile_ != nullptr) {
      auto it = segments_.find(vlogfile_number_);
      if (it != segments_.end() && !it->second.sealed &&
          it->second.size_bytes == 0 && it->second.payload_bytes == 0 &&
          it->second.offsets.empty() && it->second.roots.empty()) {
        remove_empty_active_vlog = true;
        empty_active_vlog_number = vlogfile_number_;
        segments_.erase(it);
        Log(options_.info_log,
            "DBImpl shutdown removing empty active value segment #%llu",
            (unsigned long long)empty_active_vlog_number);
      }
    }
  }

  // Close vlog first (best-effort).
  if (vlogfile_ != nullptr) {
    vlogfile_->Close();
    delete vlogfile_;
    vlogfile_ = nullptr;
    vlogfile_number_ = 0;
    vlog_head_ = 0;
  }
  if (remove_empty_active_vlog) {
    env_->RemoveFile(ValueLogFileName(dbname_, empty_active_vlog_number));
  }
  delete vlog_reader_;
  vlog_reader_ = nullptr;
  if (owns_separated_value_cache_ && separated_value_cache_ != nullptr) {
    delete separated_value_cache_;
    separated_value_cache_ = nullptr;
  }

  delete versions_;
  if (mem_ != nullptr) mem_->Unref();
  if (imm_ != nullptr) imm_->Unref();
  delete tmp_batch_;
  delete log_;
  delete logfile_;
  delete table_cache_;

  if (owns_info_log_) {
    delete options_.info_log;
  }
  if (owns_cache_) {
    delete options_.block_cache;
  }
}

Status DBImpl::OpenNewActiveSegmentLocked() {
  mutex_.AssertHeld();
  assert(vlogfile_ == nullptr);
  const uint64_t segno = versions_->NewFileNumber();
  WritableFile* vf = nullptr;
  mutex_.Unlock();
  Status s = env_->NewWritableFile(ValueLogFileName(dbname_, segno), &vf);
  mutex_.Lock();
  if (!s.ok()) {
    delete vf;
    return s;
  }
  vlogfile_ = vf;
  vlogfile_number_ = segno;
  vlog_head_ = 0;
  SegmentMeta meta;
  meta.number = segno;
  meta.sealed = false;
  segments_[segno] = std::move(meta);
  Log(options_.info_log, "Open active value segment #%llu: %s",
      (unsigned long long)segno, ValueLogFileName(dbname_, segno).c_str());
  return Status::OK();
}

Status DBImpl::SealActiveSegmentLocked() {
  mutex_.AssertHeld();
  if (vlogfile_ == nullptr) return Status::OK();
  auto it = segments_.find(vlogfile_number_);
  if (it == segments_.end()) return Status::Corruption("missing active segment meta");
  SegmentMeta& meta = it->second;
  if (meta.sealed) return Status::OK();

  std::string footer;
  std::vector<uint32_t> key_sizes;
  std::vector<uint32_t> value_sizes;
  key_sizes.reserve(meta.roots.size());
  value_sizes.reserve(meta.roots.size());
  for (uint64_t root_id : meta.roots) {
    if (root_id == 0 || root_id >= root_index_.size()) {
      return Status::Corruption("missing value root while sealing segment");
    }
    const RootLocation& loc = root_index_[root_id];
    key_sizes.push_back(loc.key_len);
    value_sizes.push_back(loc.value_len);
  }
  Status s = BuildValueSegmentFooterV2(meta.offsets, meta.roots, key_sizes,
                                       value_sizes, meta.size_bytes, &footer);
  if (!s.ok()) return s;
  meta.payload_bytes = meta.size_bytes;

  WritableFile* file = vlogfile_;
  const uint64_t segno = vlogfile_number_;
  mutex_.Unlock();
  s = file->Append(footer);
  // Relaxed background sync policy: skip Sync() when sealing value segments.
  if (s.ok()) s = file->Close();
  mutex_.Lock();
  delete file;
  vlogfile_ = nullptr;
  vlogfile_number_ = 0;
  vlog_head_ = 0;
  if (!s.ok()) return s;

  meta.size_bytes += footer.size();
  physical_storage_bytes_written_ += footer.size();
  meta.sealed = true;
  Log(options_.info_log, "Seal value segment #%llu (%zu slots, %llu bytes)",
      (unsigned long long)segno, meta.offsets.size(),
      (unsigned long long)meta.size_bytes);
  return Status::OK();
}

Status DBImpl::RecoverValueLogsLocked() {
  mutex_.AssertHeld();

  segments_.clear();
  root_index_.clear();
  root_index_.resize(1);
  next_root_id_ = 1;

  std::vector<std::string> filenames;
  Status s = env_->GetChildren(dbname_, &filenames);
  if (!s.ok()) return s;

  std::vector<uint64_t> vlog_numbers;
  uint64_t number = 0;
  FileType type;
  for (const std::string& filename : filenames) {
    if (ParseFileName(filename, &number, &type) && type == kValueLogFile) {
      vlog_numbers.push_back(number);
    }
  }
  std::sort(vlog_numbers.begin(), vlog_numbers.end());

  for (uint64_t segno : vlog_numbers) {
    const std::string fname = ValueLogFileName(dbname_, segno);
    uint64_t file_size = 0;
    s = env_->GetFileSize(fname, &file_size);
    if (!s.ok()) return s;

    if (file_size == 0) {
      Log(options_.info_log,
          "RecoverValueLogsLocked: removing empty value segment #%llu (%s)",
          (unsigned long long)segno, fname.c_str());
      Status rs = env_->RemoveFile(fname);
      if (!rs.ok()) {
        Log(options_.info_log,
            "RecoverValueLogsLocked: failed to remove empty value segment #%llu: %s",
            (unsigned long long)segno, rs.ToString().c_str());
      }
      continue;
    }

    RandomAccessFile* file = nullptr;
    s = env_->NewRandomAccessFile(fname, &file);
    if (!s.ok()) {
      delete file;
      return s;
    }

    auto read_exact = [&](uint64_t offset, size_t n, char* dst) -> Status {
      Slice fragment;
      Status rs = file->Read(offset, n, &fragment, dst);
      if (rs.ok() && fragment.size() != n) {
        rs = Status::Corruption("short value-log read");
      }
      if (rs.ok() && fragment.data() != dst) {
        std::memcpy(dst, fragment.data(), n);
      }
      return rs;
    };

    SegmentMeta meta;
    meta.number = segno;
    meta.sealed = true;

    uint64_t usable_size = file_size;
    uint64_t index_offset = 0;
    uint64_t meta_offset = 0;
    uint32_t count = 0;
    bool have_footer = false;
    bool have_footer_entry_meta = false;
    std::vector<ValueSegmentFooterEntryMeta> footer_entry_meta;
    if (file_size >= kValueSegmentFooterTrailerV2Size) {
      char trailer[kValueSegmentFooterTrailerV2Size];
      s = read_exact(file_size - kValueSegmentFooterTrailerV2Size,
                     sizeof(trailer), trailer);
      if (!s.ok()) {
        delete file;
        return s;
      }
      const uint32_t magic = DecodeFixed32(trailer + 20);
      if (magic == kValueSegmentFooterMagicV2) {
        index_offset = DecodeFixed64(trailer);
        meta_offset = DecodeFixed64(trailer + 8);
        count = DecodeFixed32(trailer + 16);
        const uint64_t expected_meta_offset =
            index_offset + static_cast<uint64_t>(count) * sizeof(uint64_t);
        const uint64_t footer_size =
            static_cast<uint64_t>(count) * sizeof(uint64_t) +
            static_cast<uint64_t>(count) * kValueSegmentEntryMetaSize +
            kValueSegmentFooterTrailerV2Size;
        if (index_offset <= file_size && meta_offset == expected_meta_offset &&
            index_offset + footer_size == file_size) {
          have_footer = true;
          have_footer_entry_meta = true;
          usable_size = index_offset;
          meta.size_bytes = file_size;
          meta.payload_bytes = usable_size;
          meta.offsets.resize(count);
          if (count > 0) {
            std::string index_bytes;
            index_bytes.resize(static_cast<size_t>(count) * sizeof(uint64_t));
            s = read_exact(index_offset, index_bytes.size(), &index_bytes[0]);
            if (!s.ok()) {
              delete file;
              return s;
            }
            for (uint32_t i = 0; i < count; ++i) {
              meta.offsets[i] = DecodeFixed64(index_bytes.data() + i * sizeof(uint64_t));
            }

            std::string meta_bytes;
            meta_bytes.resize(static_cast<size_t>(count) * kValueSegmentEntryMetaSize);
            s = read_exact(meta_offset, meta_bytes.size(), &meta_bytes[0]);
            if (!s.ok()) {
              delete file;
              return s;
            }
            footer_entry_meta.resize(count);
            for (uint32_t i = 0; i < count; ++i) {
              const char* m = meta_bytes.data() +
                              static_cast<size_t>(i) * kValueSegmentEntryMetaSize;
              footer_entry_meta[i].root = DecodeFixed64(m);
              footer_entry_meta[i].key_len = DecodeFixed32(m + 8);
              footer_entry_meta[i].value_len = DecodeFixed32(m + 12);
            }
          }
        }
      }
    }
    if (!have_footer && file_size >= kValueSegmentFooterTrailerSize) {
      char trailer[kValueSegmentFooterTrailerSize];
      s = read_exact(file_size - kValueSegmentFooterTrailerSize,
                     sizeof(trailer), trailer);
      if (!s.ok()) {
        delete file;
        return s;
      }
      const uint32_t magic = DecodeFixed32(trailer + 12);
      if (magic == kValueSegmentFooterMagic) {
        index_offset = DecodeFixed64(trailer);
        count = DecodeFixed32(trailer + 8);
        const uint64_t footer_size =
            static_cast<uint64_t>(count) * sizeof(uint64_t) +
            kValueSegmentFooterTrailerSize;
        if (index_offset <= file_size && index_offset + footer_size == file_size) {
          have_footer = true;
          usable_size = index_offset;
          meta.size_bytes = file_size;
          meta.payload_bytes = usable_size;
          meta.offsets.resize(count);
          if (count > 0) {
            std::string index_bytes;
            index_bytes.resize(static_cast<size_t>(count) * sizeof(uint64_t));
            s = read_exact(index_offset, index_bytes.size(), &index_bytes[0]);
            if (!s.ok()) {
              delete file;
              return s;
            }
            for (uint32_t i = 0; i < count; ++i) {
              meta.offsets[i] = DecodeFixed64(index_bytes.data() + i * sizeof(uint64_t));
            }
          }
        }
      }
    }

    if (!have_footer) {
      meta.sealed = true;
      meta.size_bytes = 0;
      meta.payload_bytes = 0;
      uint64_t offset = 0;
      while (offset + kValueSegmentRecordHeaderSize <= file_size) {
        char header[kValueSegmentRecordHeaderSize];
        s = read_exact(offset, sizeof(header), header);
        if (!s.ok()) {
          delete file;
          return s;
        }
        const uint32_t key_len = DecodeFixed32(header + 8);
        const uint32_t value_len = DecodeFixed32(header + 12);
        const uint64_t record_size = static_cast<uint64_t>(kValueSegmentRecordHeaderSize) +
                                     key_len + value_len;
        if (record_size == 0 || offset + record_size > file_size) break;
        meta.offsets.push_back(offset);
        offset += record_size;
      }
      meta.size_bytes = offset;
      meta.payload_bytes = offset;
    }

    meta.roots.reserve(meta.offsets.size());
    meta.live.assign(meta.offsets.size(), 1);
    for (uint32_t slot = 0; slot < meta.offsets.size(); ++slot) {
      ValueID root_id = 0;
      uint32_t key_len = 0;
      uint32_t value_len = 0;
      if (have_footer_entry_meta) {
        root_id = footer_entry_meta[slot].root;
        key_len = footer_entry_meta[slot].key_len;
        value_len = footer_entry_meta[slot].value_len;
      } else {
        char header[kValueSegmentRecordHeaderSize];
        s = read_exact(meta.offsets[slot], sizeof(header), header);
        if (!s.ok()) {
          delete file;
          return s;
        }
        root_id = DecodeFixed64(header);
        key_len = DecodeFixed32(header + 8);
        value_len = DecodeFixed32(header + 12);
      }
      meta.roots.push_back(root_id);
      if (root_id >= root_index_.size()) root_index_.resize(root_id + 1);
      RootLocation& loc = root_index_[root_id];
      loc.segment = static_cast<uint32_t>(segno);
      loc.slot = slot;
      loc.key_len = key_len;
      loc.value_len = value_len;
      loc.record_offset = meta.offsets[slot];
      loc.value_offset = meta.offsets[slot] + kValueSegmentRecordHeaderSize + key_len;
      if (root_id >= next_root_id_) next_root_id_ = root_id + 1;
    }
    segments_[segno] = std::move(meta);
    delete file;
  }

  return Status::OK();
}

Status DBImpl::ReadValueHandleUnlocked(ValueID root_handle, uint32_t expected_len,
                                       const Slice& user_key,
                                       std::string* value) {
  RootLocation loc;
  {
    MutexLock l(&mutex_);
    if (root_handle == 0 || root_handle >= root_index_.size()) {
      return Status::NotFound("value root missing");
    }
    loc = root_index_[root_handle];
    if (loc.segment == 0) {
      return Status::NotFound("value root missing");
    }
  }
#if !defined(NDEBUG)
  return vlog_reader_->ReadValueAt(loc.segment, loc.record_offset,
                                   expected_len != 0 ? expected_len : loc.value_len,
                                   user_key, value);
#else
  (void)user_key;
  const uint32_t value_len = expected_len != 0 ? expected_len : loc.value_len;
  return vlog_reader_->ReadValueRawAt(loc.segment, loc.value_offset, value_len,
                                      value);
#endif
}

void DBImpl::DeleteSeparatedValueCacheEntry(const Slice& /*key*/, void* value) {
  delete reinterpret_cast<std::string*>(value);
}

bool DBImpl::LookupSeparatedValueCache(ValueID root_handle,
                                       uint32_t expected_len,
                                       std::string* value) {
  if (root_handle == 0 || expected_len == 0) return false;

  if (expected_len <= separated_value_cache_max_value_len_) {
    ThreadLocalSeparatedValueCache& tls_cache = GetThreadLocalSeparatedValueCache();
    ThreadLocalSeparatedValueCacheEntry& entry =
        tls_cache[ThreadLocalSeparatedValueCacheIndex(root_handle)];
    if (entry.handle == root_handle && entry.value_len == expected_len &&
        !entry.value.empty()) {
      value->assign(entry.value);
      separated_value_cache_tls_hits_.fetch_add(1, std::memory_order_relaxed);
      return true;
    }
  }

  if (separated_value_cache_ == nullptr) return false;

  char cache_key_buf[sizeof(uint64_t)];
  EncodeFixed64(cache_key_buf, root_handle);
  Cache::Handle* handle =
      separated_value_cache_->Lookup(Slice(cache_key_buf, sizeof(cache_key_buf)));
  if (handle == nullptr) return false;

  const std::string* cached =
      reinterpret_cast<const std::string*>(separated_value_cache_->Value(handle));
  if (expected_len != 0 && cached->size() != expected_len) {
    separated_value_cache_->Release(handle);
    return false;
  }
  value->assign(*cached);
  separated_value_cache_shared_hits_.fetch_add(1, std::memory_order_relaxed);
  if (expected_len <= separated_value_cache_max_value_len_) {
    ThreadLocalSeparatedValueCache& tls_cache = GetThreadLocalSeparatedValueCache();
    ThreadLocalSeparatedValueCacheEntry& entry =
        tls_cache[ThreadLocalSeparatedValueCacheIndex(root_handle)];
    entry.handle = root_handle;
    entry.value_len = static_cast<uint32_t>(cached->size());
    entry.value.assign(*cached);
  }
  separated_value_cache_->Release(handle);
  return true;
}

void DBImpl::InsertSeparatedValueCache(ValueID root_handle,
                                       const std::string& value) {
  if (root_handle == 0) return;

  if (value.size() <= separated_value_cache_max_value_len_) {
    ThreadLocalSeparatedValueCache& tls_cache = GetThreadLocalSeparatedValueCache();
    ThreadLocalSeparatedValueCacheEntry& entry =
        tls_cache[ThreadLocalSeparatedValueCacheIndex(root_handle)];
    entry.handle = root_handle;
    entry.value_len = static_cast<uint32_t>(value.size());
    entry.value = value;
  }

  if (separated_value_cache_ == nullptr ||
      value.size() > separated_value_cache_max_value_len_) {
    return;
  }

  char cache_key_buf[sizeof(uint64_t)];
  EncodeFixed64(cache_key_buf, root_handle);
  std::string* cached = new std::string(value);
  Cache::Handle* handle = separated_value_cache_->Insert(
      Slice(cache_key_buf, sizeof(cache_key_buf)), cached,
      cached->size() + sizeof(std::string) + sizeof(uint64_t),
      &DBImpl::DeleteSeparatedValueCacheEntry);
  separated_value_cache_inserts_.fetch_add(1, std::memory_order_relaxed);
  separated_value_cache_->Release(handle);
}

void DBImpl::EraseSeparatedValueCache(ValueID root_handle) {
  if (root_handle == 0 || separated_value_cache_ == nullptr) return;
  char cache_key_buf[sizeof(uint64_t)];
  EncodeFixed64(cache_key_buf, root_handle);
  separated_value_cache_->Erase(Slice(cache_key_buf, sizeof(cache_key_buf)));
}

bool DBImpl::MarkValueHandleDeadLocked(ValueID root_handle) {
  mutex_.AssertHeld();
  if (root_handle == 0 || root_handle >= root_index_.size()) return false;
  const RootLocation loc = root_index_[root_handle];
  if (loc.segment == 0) return false;

  const uint64_t seg = static_cast<uint64_t>(loc.segment);
  const uint32_t slot = loc.slot;
  auto sit = segments_.find(seg);
  if (sit == segments_.end()) {
    root_index_[root_handle] = RootLocation{};
    return false;
  }
  SegmentMeta& meta = sit->second;
  if (slot >= meta.live.size()) {
    root_index_[root_handle] = RootLocation{};
    return false;
  }
  if (meta.live[slot]) {
    meta.live[slot] = 0;
    ++meta.dead_slots;
  }
  root_index_[root_handle] = RootLocation{};
  EraseSeparatedValueCache(root_handle);
  return true;
}

Status DBImpl::ResolveValueRefForRead(const Slice& user_key, const Slice& raw_ref,
                                      std::string* value) {
  ValueID handle = 0;
  uint32_t value_len = 0;
  if (!DecodeValueRef(raw_ref, &handle, &value_len)) {
    value->assign(raw_ref.data(), raw_ref.size());
    return Status::OK();
  }
  if (LookupSeparatedValueCache(handle, value_len, value)) {
    return Status::OK();
  }
  Status s = ReadValueHandleUnlocked(handle, value_len, user_key, value);
  if (s.ok()) {
    InsertSeparatedValueCache(handle, *value);
  }
  return s;
}

Status DBImpl::NewDB() {
  VersionEdit new_db;
  new_db.SetComparatorName(user_comparator()->Name());
  new_db.SetLogNumber(0);
  new_db.SetNextFile(2);
  new_db.SetLastSequence(0);

  const std::string manifest = DescriptorFileName(dbname_, 1);
  WritableFile* file;
  Status s = env_->NewWritableFile(manifest, &file);
  if (!s.ok()) {
    return s;
  }
  {
    log::Writer log(file);
    std::string record;
    new_db.EncodeTo(&record);
    s = log.AddRecord(record);
    if (s.ok()) {
      s = file->Sync();
    }
    if (s.ok()) {
      s = file->Close();
    }
  }
  delete file;
  if (s.ok()) {
    // Make "CURRENT" file that points to the new manifest file.
    s = SetCurrentFile(env_, dbname_, 1);
  } else {
    env_->RemoveFile(manifest);
  }
  return s;
}

void DBImpl::MaybeIgnoreError(Status* s) const {
  if (s->ok() || options_.paranoid_checks) {
    // No change needed
  } else {
    Log(options_.info_log, "Ignoring error %s", s->ToString().c_str());
    *s = Status::OK();
  }
}

void DBImpl::RemoveObsoleteFiles() {
  mutex_.AssertHeld();

  if (!bg_error_.ok()) {
    // After a background error, we don't know whether a new version may
    // or may not have been committed, so we cannot safely garbage collect.
    return;
  }

  // Make a set of all of the live files
  std::set<uint64_t> live = pending_outputs_;
  versions_->AddLiveFiles(&live);

  std::vector<std::string> filenames;
  env_->GetChildren(dbname_, &filenames);  // Ignoring errors on purpose
  uint64_t number;
  FileType type;
  std::vector<std::string> files_to_delete;
  for (std::string& filename : filenames) {
    if (ParseFileName(filename, &number, &type)) {
      bool keep = true;
      switch (type) {
        case kLogFile:
          keep = ((number >= versions_->LogNumber()) ||
                  (number == versions_->PrevLogNumber()));
          break;
        case kDescriptorFile:
          // Keep my manifest file, and any newer incarnations'
          // (in case there is a race that allows other incarnations)
          keep = (number >= versions_->ManifestFileNumber());
          break;
        case kTableFile:
          keep = (live.find(number) != live.end());
          break;
        case kTempFile:
          // Any temp files that are currently being written to must
          // be recorded in pending_outputs_, which is inserted into "live"
          keep = (live.find(number) != live.end());
          break;
        case kCurrentFile:
        case kDBLockFile:
        case kInfoLogFile:
        case kValueLogFile:
        case kRedirectLogFile:
          keep = true;
          break;
      }

      if (!keep) {
        files_to_delete.push_back(std::move(filename));
        if (type == kTableFile) {
          table_cache_->Evict(number);
        }
        Log(options_.info_log, "Delete type=%d #%lld\n", static_cast<int>(type),
            static_cast<unsigned long long>(number));
      }
    }
  }

  // While deleting all files unblock other threads. All files being deleted
  // have unique names which will not collide with newly created files and
  // are therefore safe to delete while allowing other threads to proceed.
  mutex_.Unlock();
  for (const std::string& filename : files_to_delete) {
    env_->RemoveFile(dbname_ + "/" + filename);
  }
  mutex_.Lock();
}
void DBImpl::RemoveObsoleteLogFilesLocked() {
  mutex_.AssertHeld();
  if (!bg_error_.ok()) return;

  const uint64_t lognum = versions_->LogNumber();
  const uint64_t prevlog = versions_->PrevLogNumber();
  const uint64_t manifest = versions_->ManifestFileNumber();

  std::vector<std::string> filenames;
  env_->GetChildren(dbname_, &filenames);

  uint64_t number;
  FileType type;
  std::vector<std::string> files_to_delete;

  for (const std::string& filename : filenames) {
    if (!ParseFileName(filename, &number, &type)) continue;

    bool keep = true;
    switch (type) {
      case kLogFile:
        keep = (number >= lognum || number == prevlog);
        break;

      case kDescriptorFile:
        // 不想在 flush 删 manifest 的话，把这段整个删掉即可
        keep = (number >= manifest);
        break;

      default:
        // 其他类型一律不碰
        keep = true;
        break;
    }

    if (!keep) {
      files_to_delete.push_back(filename);
      Log(options_.info_log, "Delete(log/meta) type=%d #%llu",
          static_cast<int>(type),
          static_cast<unsigned long long>(number));
    }
  }

  mutex_.Unlock();
  for (const auto& filename : files_to_delete) {
    const std::string full_path = dbname_ + "/" + filename;
    if (env_->FileExists(full_path)) {
      env_->RemoveFile(full_path);
    }
  }
  mutex_.Lock();
}
void DBImpl::RemoveObsoleteTableFilesLocked() {
  mutex_.AssertHeld();
  if (!bg_error_.ok()) return;

  std::set<uint64_t> live_tables = pending_outputs_;
  versions_->AddLiveFiles(&live_tables);

  std::vector<std::string> filenames;
  env_->GetChildren(dbname_, &filenames);

  uint64_t number;
  FileType type;
  std::vector<std::string> files_to_delete;
  std::vector<uint64_t> file_numbers_to_delete;
  std::vector<uint64_t> tables_to_evict;
  std::set<uint64_t> seen_table_like_files;

  for (const std::string& filename : filenames) {
    if (!ParseFileName(filename, &number, &type)) continue;
    if (type != kTableFile && type != kTempFile) continue;

    seen_table_like_files.insert(number);

    if (live_tables.find(number) != live_tables.end()) {
      obsolete_table_delete_epochs_.erase(number);
      continue;
    }

    uint32_t& epochs = obsolete_table_delete_epochs_[number];
    ++epochs;
    if (epochs < 2) {
      Log(options_.info_log,
          "Defer delete(table/tmp) type=%d #%llu epoch=%u",
          static_cast<int>(type),
          static_cast<unsigned long long>(number),
          static_cast<unsigned>(epochs));
      continue;
    }

    files_to_delete.push_back(filename);
    file_numbers_to_delete.push_back(number);
    if (type == kTableFile) tables_to_evict.push_back(number);
    Log(options_.info_log, "Delete(table/tmp) type=%d #%llu",
        static_cast<int>(type),
        static_cast<unsigned long long>(number));
  }

  for (auto it = obsolete_table_delete_epochs_.begin();
       it != obsolete_table_delete_epochs_.end();) {
    const uint64_t n = it->first;
    if (live_tables.find(n) != live_tables.end() ||
        seen_table_like_files.find(n) == seen_table_like_files.end()) {
      it = obsolete_table_delete_epochs_.erase(it);
    } else {
      ++it;
    }
  }

  mutex_.Unlock();
  for (uint64_t n : tables_to_evict) {
    table_cache_->Evict(n);
  }
  for (const auto& filename : files_to_delete) {
    const std::string full_path = dbname_ + "/" + filename;
    if (env_->FileExists(full_path)) {
      env_->RemoveFile(full_path);
    }
  }
  mutex_.Lock();

  for (uint64_t n : file_numbers_to_delete) {
    obsolete_table_delete_epochs_.erase(n);
  }
}

Status DBImpl::Recover(VersionEdit* edit, bool* save_manifest) {
  mutex_.AssertHeld();

  // Ignore error from CreateDir since the creation of the DB is
  // committed only when the descriptor is created, and this directory
  // may already exist from a previous failed creation attempt.
  env_->CreateDir(dbname_);
  assert(db_lock_ == nullptr);
  Status s = env_->LockFile(LockFileName(dbname_), &db_lock_);
  if (!s.ok()) {
    return s;
  }

  if (!env_->FileExists(CurrentFileName(dbname_))) {
    if (options_.create_if_missing) {
      Log(options_.info_log, "Creating DB %s since it was missing.",
          dbname_.c_str());
      s = NewDB();
      if (!s.ok()) {
        return s;
      }
    } else {
      return Status::InvalidArgument(
          dbname_, "does not exist (create_if_missing is false)");
    }
  } else {
    if (options_.error_if_exists) {
      return Status::InvalidArgument(dbname_,
                                     "exists (error_if_exists is true)");
    }
  }

  s = versions_->Recover(save_manifest);
  if (!s.ok()) {
    return s;
  }
  SequenceNumber max_sequence(0);

  // Recover from all newer log files than the ones named in the
  // descriptor (new log files may have been added by the previous
  // incarnation without registering them in the descriptor).
  //
  // Note that PrevLogNumber() is no longer used, but we pay
  // attention to it in case we are recovering a database
  // produced by an older version of leveldb.
  const uint64_t min_log = versions_->LogNumber();
  const uint64_t prev_log = versions_->PrevLogNumber();
  std::vector<std::string> filenames;
  s = env_->GetChildren(dbname_, &filenames);
  if (!s.ok()) {
    return s;
  }
  std::set<uint64_t> expected;
  versions_->AddLiveFiles(&expected);
  uint64_t number;
  FileType type;
  std::vector<uint64_t> logs;
  for (size_t i = 0; i < filenames.size(); i++) {
    if (ParseFileName(filenames[i], &number, &type)) {
      expected.erase(number);
      if (type == kLogFile && ((number >= min_log) || (number == prev_log)))
        logs.push_back(number);
    }
  }
  if (!expected.empty()) {
    char buf[50];
    std::snprintf(buf, sizeof(buf), "%d missing files; e.g.",
                  static_cast<int>(expected.size()));
    return Status::Corruption(buf, TableFileName(dbname_, *(expected.begin())));
  }

  // Recover in the order in which the logs were generated
  std::sort(logs.begin(), logs.end());
  for (size_t i = 0; i < logs.size(); i++) {
    s = RecoverLogFile(logs[i], (i == logs.size() - 1), save_manifest, edit,
                       &max_sequence);
    if (!s.ok()) {
      return s;
    }

    // The previous incarnation may not have written any MANIFEST
    // records after allocating this log number.  So we manually
    // update the file number allocation counter in VersionSet.
    versions_->MarkFileNumberUsed(logs[i]);
  }

  if (versions_->LastSequence() < max_sequence) {
    versions_->SetLastSequence(max_sequence);
  }

  return RecoverValueLogsLocked();
}

Status DBImpl::RecoverLogFile(uint64_t log_number, bool last_log,
                              bool* save_manifest, VersionEdit* edit,
                              SequenceNumber* max_sequence) {
  struct LogReporter : public log::Reader::Reporter {
    Env* env;
    Logger* info_log;
    const char* fname;
    Status* status;  // null if options_.paranoid_checks==false
    void Corruption(size_t bytes, const Status& s) override {
      Log(info_log, "%s%s: dropping %d bytes; %s",
          (this->status == nullptr ? "(ignoring error) " : ""), fname,
          static_cast<int>(bytes), s.ToString().c_str());
      if (this->status != nullptr && this->status->ok()) *this->status = s;
    }
  };

  mutex_.AssertHeld();

  // Open the log file
  std::string fname = LogFileName(dbname_, log_number);
  SequentialFile* file;
  Status status = env_->NewSequentialFile(fname, &file);
  if (!status.ok()) {
    MaybeIgnoreError(&status);
    return status;
  }

  // Create the log reader.
  LogReporter reporter;
  reporter.env = env_;
  reporter.info_log = options_.info_log;
  reporter.fname = fname.c_str();
  reporter.status = (options_.paranoid_checks ? &status : nullptr);
  // We intentionally make log::Reader do checksumming even if
  // paranoid_checks==false so that corruptions cause entire commits
  // to be skipped instead of propagating bad information (like overly
  // large sequence numbers).
  log::Reader reader(file, &reporter, true /*checksum*/, 0 /*initial_offset*/);
  Log(options_.info_log, "Recovering log #%llu",
      (unsigned long long)log_number);

  // Read all the records and add to a memtable
  std::string scratch;
  Slice record;
  WriteBatch batch;
  int compactions = 0;
  MemTable* mem = nullptr;
  while (reader.ReadRecord(&record, &scratch) && status.ok()) {
    if (record.size() < 12) {
      reporter.Corruption(record.size(),
                          Status::Corruption("log record too small"));
      continue;
    }
    WriteBatchInternal::SetContents(&batch, record);

    if (mem == nullptr) {
      mem = new MemTable(internal_comparator_);
      mem->Ref();
    }
    status = WriteBatchInternal::InsertInto(&batch, mem);
    MaybeIgnoreError(&status);
    if (!status.ok()) {
      break;
    }
    const SequenceNumber last_seq = WriteBatchInternal::Sequence(&batch) +
                                    WriteBatchInternal::Count(&batch) - 1;
    if (last_seq > *max_sequence) {
      *max_sequence = last_seq;
    }

    if (mem->ApproximateMemoryUsage() > options_.write_buffer_size) {
      compactions++;
      *save_manifest = true;
      uint64_t pending_recovery_output = 0;
      status = WriteLevel0Table(mem, edit, nullptr, &pending_recovery_output);
      pending_outputs_.erase(pending_recovery_output);
      mem->Unref();
      mem = nullptr;
      if (!status.ok()) {
        // Reflect errors immediately so that conditions like full
        // file-systems cause the DB::Open() to fail.
        break;
      }
    }
  }

  delete file;

  // See if we should keep reusing the last log file.
  if (status.ok() && options_.reuse_logs && last_log && compactions == 0) {
    assert(logfile_ == nullptr);
    assert(log_ == nullptr);
    assert(mem_ == nullptr);
    uint64_t lfile_size;
    if (env_->GetFileSize(fname, &lfile_size).ok() &&
        env_->NewAppendableFile(fname, &logfile_).ok()) {
      Log(options_.info_log, "Reusing old log %s \n", fname.c_str());
      log_ = new log::Writer(logfile_, lfile_size);
      logfile_number_ = log_number;
      if (mem != nullptr) {
        mem_ = mem;
        mem = nullptr;
      } else {
        // mem can be nullptr if lognum exists but was empty.
        mem_ = new MemTable(internal_comparator_);
        mem_->Ref();
      }
    }
  }

  if (mem != nullptr) {
    // mem did not get reused; compact it.
    if (status.ok()) {
      *save_manifest = true;
      uint64_t pending_recovery_output = 0;
      status = WriteLevel0Table(mem, edit, nullptr, &pending_recovery_output);
      pending_outputs_.erase(pending_recovery_output);
    }
    mem->Unref();
  }

  return status;
}

Status DBImpl::WriteLevel0Table(MemTable* mem, VersionEdit* edit,
                                Version* base, uint64_t* pending_output_number) {
  mutex_.AssertHeld();
  const uint64_t start_micros = env_->NowMicros();
  FileMetaData meta;
  meta.number = versions_->NewFileNumber();
  pending_outputs_.insert(meta.number);
  Iterator* iter = mem->NewIterator();
  Log(options_.info_log, "Level-0 table #%llu: started",
      (unsigned long long)meta.number);

  Status s;
  {
    mutex_.Unlock();
    s = BuildTable(dbname_, env_, options_, table_cache_, iter, &meta);
    mutex_.Lock();
  }

  Log(options_.info_log, "Level-0 table #%llu: %lld bytes %s",
      (unsigned long long)meta.number, (unsigned long long)meta.file_size,
      s.ToString().c_str());
  delete iter;

  if (pending_output_number != nullptr) {
    *pending_output_number = meta.number;
  }

  // Note that if file_size is zero, the file has been deleted and
  // should not be added to the manifest.
  int level = 0;
  if (s.ok() && meta.file_size > 0) {
    const Slice min_user_key = meta.smallest.user_key();
    const Slice max_user_key = meta.largest.user_key();
    if (base != nullptr) {
      level = base->PickLevelForMemTableOutput(min_user_key, max_user_key);
    }
    edit->AddFile(level, meta.number, meta.file_size, meta.smallest,
                  meta.largest);
  }

  CompactionStats stats;
  stats.micros = env_->NowMicros() - start_micros;
  stats.bytes_written = meta.file_size;
  stats_[level].Add(stats);
  flush_count_ += 1;
  flush_total_micros_ += stats.micros;
  flush_output_bytes_ += meta.file_size;
  physical_storage_bytes_written_ += meta.file_size;
  return s;
}

void DBImpl::CompactMemTable() {
  mutex_.AssertHeld();
  assert(imm_ != nullptr);

  // Save the contents of the memtable as a new Table
  VersionEdit edit;
  Version* base = versions_->current();
  base->Ref();
  uint64_t pending_l0_output = 0;
  Status s = WriteLevel0Table(imm_, &edit, base, &pending_l0_output);
  base->Unref();

  if (s.ok() && shutting_down_.load(std::memory_order_acquire)) {
    s = Status::IOError("Deleting DB during memtable compaction");
  }

  // Replace immutable memtable with the generated Table
  if (s.ok()) {
    edit.SetPrevLogNumber(0);
    edit.SetLogNumber(logfile_number_);  // Earlier logs no longer needed
    s = versions_->LogAndApply(&edit, &mutex_);
  }

  if (pending_l0_output != 0) {
    pending_outputs_.erase(pending_l0_output);
  }

  if (s.ok()) {
    // Commit to the new state
    imm_->Unref();
    imm_ = nullptr;
    has_imm_.store(false, std::memory_order_release);
    RemoveObsoleteLogFilesLocked();
  } else {
    RecordBackgroundError(s);
  }
}

void DBImpl::CompactRange(const Slice* begin, const Slice* end) {
  int max_level_with_files = 1;
  {
    MutexLock l(&mutex_);
    Version* base = versions_->current();
    for (int level = 1; level < config::kNumLevels; level++) {
      if (base->OverlapInLevel(level, begin, end)) {
        max_level_with_files = level;
      }
    }
  }
  TEST_CompactMemTable();  // TODO(sanjay): Skip if memtable does not overlap
  for (int level = 0; level < max_level_with_files; level++) {
    TEST_CompactRange(level, begin, end);
  }
}

void DBImpl::TEST_CompactRange(int level, const Slice* begin,
                               const Slice* end) {
  assert(level >= 0);
  assert(level + 1 < config::kNumLevels);

  InternalKey begin_storage, end_storage;

  ManualCompaction manual;
  manual.level = level;
  manual.done = false;
  if (begin == nullptr) {
    manual.begin = nullptr;
  } else {
    begin_storage = InternalKey(*begin, kMaxSequenceNumber, kValueTypeForSeek);
    manual.begin = &begin_storage;
  }
  if (end == nullptr) {
    manual.end = nullptr;
  } else {
    end_storage = InternalKey(*end, 0, static_cast<ValueType>(0));
    manual.end = &end_storage;
  }

  MutexLock l(&mutex_);
  while (!manual.done && !shutting_down_.load(std::memory_order_acquire) &&
         bg_error_.ok()) {
    if (manual_compaction_ == nullptr) {  // Idle
      manual_compaction_ = &manual;
      MaybeScheduleCompaction();
    } else {  // Running either my compaction or another compaction.
      background_work_finished_signal_.Wait();
    }
  }
  // Finish current background compaction in the case where
  // `background_work_finished_signal_` was signalled due to an error.
  while (background_compaction_scheduled_ | background_flush_scheduled_) {
    background_work_finished_signal_.Wait();
  }
  if (manual_compaction_ == &manual) {
    // Cancel my manual compaction since we aborted early for some reason.
    manual_compaction_ = nullptr;
  }
}

Status DBImpl::TEST_CompactMemTable() {
  // nullptr batch means just wait for earlier writes to be done
  Status s = Write(WriteOptions(), nullptr);
  if (s.ok()) {
    // Wait until the compaction completes
    MutexLock l(&mutex_);
    while (imm_ != nullptr && bg_error_.ok()) {
      background_work_finished_signal_.Wait();
    }
    if (imm_ != nullptr) {
      s = bg_error_;
    }
  }
  return s;
}

void DBImpl::RecordBackgroundError(const Status& s) {
  mutex_.AssertHeld();
  if (bg_error_.ok()) {
    bg_error_ = s;
    background_work_finished_signal_.SignalAll();
  }
}
bool DBImpl::NeedsGC() {
  mutex_.AssertHeld();
  for (const auto& entry : segments_) {
    const SegmentMeta& meta = entry.second;
    if (!meta.sealed) continue;
    const uint64_t total = meta.live.size();
    if (total == 0) continue;
    const double ratio = static_cast<double>(meta.dead_slots) /
                         static_cast<double>(total);
    if (ratio >= kGCThreshold) return true;
  }
  return false;
}

void DBImpl::MaybeScheduleCompaction() {
  mutex_.AssertHeld();

  if (shutting_down_.load(std::memory_order_acquire) || !bg_error_.ok()) {
    return;
  }

  if (!background_flush_scheduled_ && imm_ != nullptr) {
    background_flush_scheduled_ = true;
    env_->Schedule(&DBImpl::BGFlushWork, this, BackgroundWorkCategory::kFlush);
  }

  // COMPACTION（处理 levels 或 manual compaction）
  if (!background_compaction_scheduled_ && imm_ == nullptr) {
    if (manual_compaction_ != nullptr || versions_->NeedsCompaction()) {
      background_compaction_scheduled_ = true;
      env_->Schedule(&DBImpl::BGWork, this, BackgroundWorkCategory::kCompaction);
    }
  }

  if (!background_gc_scheduled_ && NeedsGC()) {
    background_gc_scheduled_ = true;
    env_->Schedule(&DBImpl::BGWorkGC, this,
                   BackgroundWorkCategory::kGarbageCollection);
  }
}

void DBImpl::BGFlushWork(void* db) {
  reinterpret_cast<DBImpl*>(db)->BackgroundFlushCall();
}

void DBImpl::BackgroundFlushCall() {
  NoteBackgroundActivity(kBackgroundActivityFlush, true);
  MutexLock l(&mutex_);
  assert(background_flush_scheduled_);
  if (shutting_down_.load(std::memory_order_acquire)) {
    // no work
  } else if (!bg_error_.ok()) {
    // no work after error
  } else {
    // perform flush: CompactMemTable expects mutex_ held and imm_ != nullptr
    if (imm_ != nullptr) {
      CompactMemTable();
    }
  }

  background_flush_scheduled_ = false;
  Log(options_.info_log,
      "BackgroundFlushCall done: shutting_down=%d bg_error=%s",
      shutting_down_.load(std::memory_order_acquire),
      bg_error_.ToString().c_str());

  // Maybe scheduling compaction/flush again after flush finished (compaction might be needed)
  MaybeScheduleCompaction(); // 保留原来的重调度逻辑
  background_work_finished_signal_.SignalAll();
  NoteBackgroundActivity(kBackgroundActivityFlush, false);
}

void DBImpl::BGWork(void* db) {
  reinterpret_cast<DBImpl*>(db)->BackgroundCall();
}

void DBImpl::BackgroundCall() {
  NoteBackgroundActivity(kBackgroundActivityCompaction, true);
  MutexLock l(&mutex_);
  assert(background_compaction_scheduled_);
  if (shutting_down_.load(std::memory_order_acquire)) {
    // No more background work when shutting down.
  } else if (!bg_error_.ok()) {
    // No more background work after a background error.
  } else {
    BackgroundCompaction();
  }

  background_compaction_scheduled_ = false;
  Log(options_.info_log,
      "BackgroundCall done: shutting_down=%d bg_error=%s",
      shutting_down_.load(std::memory_order_acquire),
      bg_error_.ToString().c_str());

  // Previous compaction may have produced too many files in a level,
  // so reschedule another compaction if needed.
  MaybeScheduleCompaction();
  background_work_finished_signal_.SignalAll();
  NoteBackgroundActivity(kBackgroundActivityCompaction, false);
}

void DBImpl::BackgroundCompaction() {
  mutex_.AssertHeld();

  if (imm_ != nullptr) {
    //CompactMemTable();
    return;
  }

  Compaction* c;
  bool is_manual = (manual_compaction_ != nullptr);
  InternalKey manual_end;
  if (is_manual) {
    ManualCompaction* m = manual_compaction_;
    c = versions_->CompactRange(m->level, m->begin, m->end);
    m->done = (c == nullptr);
    if (c != nullptr) {
      manual_end = c->input(0, c->num_input_files(0) - 1)->largest;
    }
    Log(options_.info_log,
        "Manual compaction at level-%d from %s .. %s; will stop at %s\n",
        m->level, (m->begin ? m->begin->DebugString().c_str() : "(begin)"),
        (m->end ? m->end->DebugString().c_str() : "(end)"),
        (m->done ? "(end)" : manual_end.DebugString().c_str()));
  } else {
    c = versions_->PickCompaction();
  }

  Status status;
  if (c == nullptr) {
    // Nothing to do
  } else if (!is_manual && c->IsTrivialMove()) {
    // Move file to next level
    assert(c->num_input_files(0) == 1);
    FileMetaData* f = c->input(0, 0);
    c->edit()->RemoveFile(c->level(), f->number);
    c->edit()->AddFile(c->level() + 1, f->number, f->file_size, f->smallest,
                       f->largest);
    status = versions_->LogAndApply(c->edit(), &mutex_);
    if (!status.ok()) {
      RecordBackgroundError(status);
    }
    VersionSet::LevelSummaryStorage tmp;
    Log(options_.info_log, "Moved #%lld to level-%d %lld bytes %s: %s\n",
        static_cast<unsigned long long>(f->number), c->level() + 1,
        static_cast<unsigned long long>(f->file_size),
        status.ToString().c_str(), versions_->LevelSummary(&tmp));
  } else {
    CompactionState* compact = new CompactionState(c);
    if (snapshots_.empty()) {
      status = DoGPUCompactionWork(compact);
      if (status.IsNotSupportedError()) {
        Log(options_.info_log, "GPU compaction fallback to CPU path: %s",
            status.ToString().c_str());
        status = DoCompactionWork(compact);
      }
    } else {
      status = DoCompactionWork(compact);
    }
    if (!status.ok()) {
      RecordBackgroundError(status);
    }
    CleanupCompaction(compact);
    c->ReleaseInputs();
    RemoveObsoleteTableFilesLocked();
  }
  delete c;

  if (status.ok()) {
    // Done
  } else if (shutting_down_.load(std::memory_order_acquire)) {
    // Ignore compaction errors found during shutting down
  } else {
    Log(options_.info_log, "Compaction error: %s", status.ToString().c_str());
  }

  if (is_manual) {
    ManualCompaction* m = manual_compaction_;
    if (!status.ok()) {
      m->done = true;
    }
    if (!m->done) {
      // We only compacted part of the requested range.  Update *m
      // to the range that is left to be compacted.
      m->tmp_storage = manual_end;
      m->begin = &m->tmp_storage;
    }
    manual_compaction_ = nullptr;
  }
}

void DBImpl::CleanupCompaction(CompactionState* compact) {
  mutex_.AssertHeld();
  if (compact->builder != nullptr) {
    // May happen if we get a shutdown call in the middle of compaction
    compact->builder->Abandon();
    delete compact->builder;
  } else {
    assert(compact->outfile == nullptr);
  }
  delete compact->outfile;
  for (size_t i = 0; i < compact->outputs.size(); i++) {
    const CompactionState::Output& out = compact->outputs[i];
    pending_outputs_.erase(out.number);
  }
  delete compact;
}

Status DBImpl::OpenCompactionOutputFile(CompactionState* compact) {
  assert(compact != nullptr);
  assert(compact->builder == nullptr);
  uint64_t file_number;
  {
    mutex_.Lock();
    file_number = versions_->NewFileNumber();
    pending_outputs_.insert(file_number);
    CompactionState::Output out;
    out.number = file_number;
    out.smallest.Clear();
    out.largest.Clear();
    compact->outputs.push_back(out);
    mutex_.Unlock();
  }

  // Make the output file
  std::string fname = TableFileName(dbname_, file_number);
  Status s = env_->NewWritableFile(fname, &compact->outfile);
  if (s.ok()) {
    compact->builder = new TableBuilder(options_, compact->outfile);
  }
  return s;
}

Status DBImpl::FinishCompactionOutputFile(CompactionState* compact,
                                          Iterator* input) {
  assert(compact != nullptr);
  assert(compact->outfile != nullptr);
  assert(compact->builder != nullptr);

  const uint64_t output_number = compact->current_output()->number;
  assert(output_number != 0);

  // Check for iterator errors
  Status s = input->status();
  const uint64_t current_entries = compact->builder->NumEntries();
  if (s.ok()) {
    s = compact->builder->Finish();
  } else {
    compact->builder->Abandon();
  }
  const uint64_t current_bytes = compact->builder->FileSize();
  compact->current_output()->file_size = current_bytes;
  compact->total_bytes += current_bytes;
  delete compact->builder;
  compact->builder = nullptr;

  // Finish and check for file errors
  if (s.ok()) {
    s = compact->outfile->Sync();
  }
  if (s.ok()) {
    s = compact->outfile->Close();
  }
  delete compact->outfile;
  compact->outfile = nullptr;

  if (s.ok() && current_entries > 0) {
    // Verify that the table is usable
    Iterator* iter =
        table_cache_->NewIterator(ReadOptions(), output_number, current_bytes);
    s = iter->status();
    delete iter;
    if (s.ok()) {
      Log(options_.info_log, "Generated table #%llu@%d: %lld keys, %lld bytes",
          (unsigned long long)output_number, compact->compaction->level(),
          (unsigned long long)current_entries,
          (unsigned long long)current_bytes);
    }
  }
  return s;
}

Status DBImpl::InstallCompactionResults(CompactionState* compact) {
  mutex_.AssertHeld();
  Log(options_.info_log, "Compacted %d@%d + %d@%d files => %lld bytes",
      compact->compaction->num_input_files(0), compact->compaction->level(),
      compact->compaction->num_input_files(1), compact->compaction->level() + 1,
      static_cast<long long>(compact->total_bytes));

  // Add compaction outputs
  compact->compaction->AddInputDeletions(compact->compaction->edit());
  const int level = compact->compaction->level();
  for (size_t i = 0; i < compact->outputs.size(); i++) {
    const CompactionState::Output& out = compact->outputs[i];
    compact->compaction->edit()->AddFile(level + 1, out.number, out.file_size,
                                         out.smallest, out.largest);
  }
  return versions_->LogAndApply(compact->compaction->edit(), &mutex_);
}

namespace {

Status ReadWholeFileForGPUCompaction(Env* env, const std::string& fname,
                                     std::string* data) {
  data->clear();
  uint64_t file_size = 0;
  Status s = env->GetFileSize(fname, &file_size);
  if (!s.ok()) return s;

  RandomAccessFile* file = nullptr;
  s = env->NewRandomAccessFile(fname, &file);
  if (!s.ok()) return s;

  if (file_size == 0) {
    delete file;
    return Status::OK();
  }

  if (file_size > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
    delete file;
    return Status::IOError(fname, "file too large for GPU compaction read");
  }

  data->resize(static_cast<size_t>(file_size));
  Slice result;
  s = file->Read(0, static_cast<size_t>(file_size), &result, &(*data)[0]);
  if (s.ok()) {
    if (result.size() != file_size) {
      s = Status::IOError(fname, "short read during GPU compaction");
    } else if (result.data() != data->data()) {
      data->assign(result.data(), result.size());
    }
  }

  delete file;
  return s;
}

struct GPUCompactionInputRead {
  int level = 0;
  uint64_t number = 0;
  uint64_t file_size = 0;
  std::string filename;
  std::string raw_file;
};

}  // namespace

Status DBImpl::DoGPUCompactionWork(CompactionState* compact) {
  NoteBackgroundActivity(kBackgroundActivityGPUCompaction, true);
  const uint64_t start_micros = env_->NowMicros();
  GPUCompactionTimingSample timing;

  Log(options_.info_log, "GPU compacting %d@%d + %d@%d files",
      compact->compaction->num_input_files(0), compact->compaction->level(),
      compact->compaction->num_input_files(1),
      compact->compaction->level() + 1);

  assert(versions_->NumLevelFiles(compact->compaction->level()) > 0);
  assert(compact->builder == nullptr);
  assert(compact->outfile == nullptr);
  if (!snapshots_.empty()) {
    NoteBackgroundActivity(kBackgroundActivityGPUCompaction, false);
    return Status::NotSupported("GPU compaction requires no active snapshots");
  }
  if (options_.compression != kNoCompression) {
    NoteBackgroundActivity(kBackgroundActivityGPUCompaction, false);
    return Status::NotSupported(
        "GPU compaction currently requires kNoCompression SST blocks");
  }

  mutex_.Unlock();

  Status status;
  const size_t num_inputs =
      static_cast<size_t>(compact->compaction->num_input_files(0) +
                          compact->compaction->num_input_files(1));
  timing.num_inputs = num_inputs;
  GPUInputFile* input_files_d = nullptr;
  GPUKeyValue* key_values_d = nullptr;
  char* all_files_buffer_d = nullptr;
  size_t total_num_kv = 0;
  size_t kept_num_kv = 0;
  size_t estimate_file_size = 0, data_size = 0, index_size = 0;
  size_t data_size_last_file = 0, index_size_last_file = 0;
  uint32_t num_restarts = 0, num_restarts_last_data_block = 0;
  GPUEncodePhaseTiming encode_phase_timing;
  std::vector<uint64_t> dead_roots;
  std::vector<SSTableInfo> infos;
  std::vector<FileMetaData> metas;
  std::vector<uint64_t> reserved_output_numbers;

  MallocInputFiles(&input_files_d, num_inputs);
  size_t next_input = 0;
  CompactionStats stats;
  std::vector<GPUCompactionInputRead> input_reads(num_inputs);
  std::vector<std::future<Status>> read_futures;
  read_futures.reserve(num_inputs);

  const uint64_t read_start_micros = env_->NowMicros();
  for (int which = 0; which < 2; ++which) {
    const int level = compact->compaction->level() + which;
    for (int i = 0; i < compact->compaction->num_input_files(which); ++i) {
      FileMetaData* f = compact->compaction->input(which, i);
      GPUCompactionInputRead& input = input_reads[next_input];
      input.level = level;
      input.number = f->number;
      input.file_size = f->file_size;
      input.filename = TableFileName(dbname_, f->number);
      stats.bytes_read += f->file_size;
      read_futures.emplace_back(std::async(
          std::launch::async, [this, &input]() -> Status {
            return ReadWholeFileForGPUCompaction(env_, input.filename,
                                                 &input.raw_file);
          }));
      ++next_input;
    }
  }

  for (size_t i = 0; i < read_futures.size() && status.ok(); ++i) {
    status = read_futures[i].get();
    if (!status.ok()) break;
  }
  timing.input_read_micros = env_->NowMicros() - read_start_micros;
  timing.bytes_read = stats.bytes_read;

  if (status.ok()) {
    const uint64_t upload_start_micros = env_->NowMicros();
    for (size_t i = 0; i < read_futures.size() && status.ok(); ++i) {
      AddInputFile(input_reads[i].level, input_reads[i].raw_file,
                   input_reads[i].number, &input_files_d[i]);
      std::string().swap(input_reads[i].raw_file);
    }
    timing.upload_inputs_micros = env_->NowMicros() - upload_start_micros;
    timing.bytes_uploaded = timing.bytes_read;
  }

  if (status.ok()) {
    const uint64_t decode_start_micros = env_->NowMicros();
    GPU_CHECK(cudaDeviceSynchronize());
    status = DecodeSSTables(next_input, input_files_d, total_num_kv,
                            &key_values_d);
    timing.decode_micros = env_->NowMicros() - decode_start_micros;
    timing.total_num_kv = total_num_kv;
    if (status.ok()) {
      ReleaseInputFiles(input_files_d, next_input);
      input_files_d = nullptr;
    }
  }

  if (status.ok() && total_num_kv > 0) {
    uint64_t phase_start = env_->NowMicros();
    GPUSort(key_values_d, total_num_kv);
    timing.sort_micros = env_->NowMicros() - phase_start;

    phase_start = env_->NowMicros();
    GPUCollectDeadRootHandles(key_values_d, total_num_kv, &dead_roots);
    timing.dead_root_micros = env_->NowMicros() - phase_start;

    phase_start = env_->NowMicros();
    kept_num_kv = GPUUniqueByUserKey(key_values_d, total_num_kv);
    timing.unique_micros = env_->NowMicros() - phase_start;
    timing.kept_num_kv = kept_num_kv;

    phase_start = env_->NowMicros();
    PrepareGPUCompactionLayout(kept_num_kv,
                               compact->compaction->MaxOutputFileSize(),
                               &infos);
    timing.layout_micros = env_->NowMicros() - phase_start;
    timing.num_outputs = infos.size();

    if (!infos.empty()) {
      phase_start = env_->NowMicros();
      BuildSSTablesForCompactionDevice(
          key_values_d, infos, &all_files_buffer_d, estimate_file_size,
          data_size, index_size, data_size_last_file, index_size_last_file,
          num_restarts, num_restarts_last_data_block, &encode_phase_timing);
      timing.encode_micros = env_->NowMicros() - phase_start;
      timing.encode_setup_micros = encode_phase_timing.setup_micros;
      timing.encode_data_blocks_micros = encode_phase_timing.data_blocks_micros;
      timing.encode_index_blocks_micros =
          encode_phase_timing.index_blocks_micros;
    }
  }

  ReleaseSource(input_files_d, key_values_d, next_input);
  input_files_d = nullptr;
  key_values_d = nullptr;

  mutex_.Lock();

  if (!status.ok()) {
    return status;
  }

  metas.resize(infos.size());
  for (size_t i = 0; i < metas.size(); ++i) {
    metas[i].number = versions_->NewFileNumber();
    pending_outputs_.insert(metas[i].number);
    reserved_output_numbers.push_back(metas[i].number);
  }
  mutex_.Unlock();

  if (!metas.empty()) {
    const uint64_t output_start_micros = env_->NowMicros();
    status = BuildTableForCompactionDevicePipeline(
        dbname_, env_, options_, table_cache_, all_files_buffer_d, metas,
        estimate_file_size, data_size, index_size, data_size_last_file,
        index_size_last_file, num_restarts, num_restarts_last_data_block);
    timing.output_micros = env_->NowMicros() - output_start_micros;
  }
  mutex_.Lock();

  if (!status.ok()) {
    for (uint64_t number : reserved_output_numbers) {
      pending_outputs_.erase(number);
    }
    return status;
  }

  for (uint64_t root_handle : dead_roots) {
    MarkValueHandleDeadLocked(root_handle);
  }

  compact->total_bytes = 0;
  for (const auto& meta : metas) {
    CompactionState::Output out;
    out.number = meta.number;
    out.file_size = meta.file_size;
    out.smallest = meta.smallest;
    out.largest = meta.largest;
    compact->outputs.push_back(out);
    compact->total_bytes += meta.file_size;
    stats.bytes_written += meta.file_size;
  }
  physical_storage_bytes_written_ += stats.bytes_written;

  stats.micros = env_->NowMicros() - start_micros;
  stats_[compact->compaction->level() + 1].Add(stats);

  const uint64_t install_start_micros = env_->NowMicros();
  status = InstallCompactionResults(compact);
  timing.install_micros = env_->NowMicros() - install_start_micros;
  VersionSet::LevelSummaryStorage tmp;
  Log(options_.info_log, "gpu compacted to: %s", versions_->LevelSummary(&tmp));
  timing.total_micros = env_->NowMicros() - start_micros;
  timing.bytes_written = stats.bytes_written;
  RecordGPUCompactionTiming(timing);
  NoteBackgroundActivity(kBackgroundActivityGPUCompaction, false);
  return status;
}

Status DBImpl::DoCompactionWork(CompactionState* compact) {
  const uint64_t start_micros = env_->NowMicros();
  int64_t imm_micros = 0;  // Micros spent doing imm_ compactions

  Log(options_.info_log, "Compacting %d@%d + %d@%d files",
      compact->compaction->num_input_files(0), compact->compaction->level(),
      compact->compaction->num_input_files(1),
      compact->compaction->level() + 1);

  assert(versions_->NumLevelFiles(compact->compaction->level()) > 0);
  assert(compact->builder == nullptr);
  assert(compact->outfile == nullptr);
  if (snapshots_.empty()) {
    compact->smallest_snapshot = versions_->LastSequence();
  } else {
    compact->smallest_snapshot = snapshots_.oldest()->sequence_number();
  }

  Iterator* input = versions_->MakeInputIterator(compact->compaction);

  // Release mutex while we're actually doing the compaction work
  mutex_.Unlock();

  input->SeekToFirst();
  Status status;
  ParsedInternalKey ikey;
  std::string current_user_key;
  bool has_current_user_key = false;
  SequenceNumber last_sequence_for_key = kMaxSequenceNumber;
  while (input->Valid() && !shutting_down_.load(std::memory_order_acquire)) {
    // Prioritize immutable compaction work
    if (has_imm_.load(std::memory_order_relaxed)) {
      const uint64_t imm_start = env_->NowMicros();
      mutex_.Lock();
      if (!background_flush_scheduled_ && imm_ != nullptr) {
        background_flush_scheduled_ = true;
        env_->Schedule(&DBImpl::BGFlushWork, this, BackgroundWorkCategory::kFlush);
      }
      while (imm_ != nullptr && !shutting_down_.load(std::memory_order_acquire)) {
        background_work_finished_signal_.Wait();
      }
      mutex_.Unlock();
      imm_micros += (env_->NowMicros() - imm_start);
      continue;
    }

    Slice key = input->key();
    if (compact->compaction->ShouldStopBefore(key) &&
        compact->builder != nullptr) {
      status = FinishCompactionOutputFile(compact, input);
      if (!status.ok()) {
        break;
      }
    }

    // Handle key/value, add to state, etc.
    bool drop = false;
    if (!ParseInternalKey(key, &ikey)) {
      // Do not hide error keys
      current_user_key.clear();
      has_current_user_key = false;
      last_sequence_for_key = kMaxSequenceNumber;
    } else {
      if (!has_current_user_key ||
          user_comparator()->Compare(ikey.user_key, Slice(current_user_key)) !=
              0) {
        // First occurrence of this user key
        current_user_key.assign(ikey.user_key.data(), ikey.user_key.size());
        has_current_user_key = true;
        last_sequence_for_key = kMaxSequenceNumber;
      }

      if (last_sequence_for_key <= compact->smallest_snapshot) {
        // Hidden by an newer entry for same user key
        drop = true;  // (A)
      } else if (ikey.type == kTypeDeletion &&
                 ikey.sequence <= compact->smallest_snapshot &&
                 compact->compaction->IsBaseLevelForKey(ikey.user_key)) {
        drop = true;
      }

      last_sequence_for_key = ikey.sequence;
    }

#if 0
    Log(options_.info_log,
        "  Compact: %s, seq %d, type: %d %d, drop: %d, is_base: %d, "
        "%d smallest_snapshot: %d",
        ikey.user_key.ToString().c_str(),
        (int)ikey.sequence, ikey.type, kTypeValue, drop,
        compact->compaction->IsBaseLevelForKey(ikey.user_key),
        (int)last_sequence_for_key, (int)compact->smallest_snapshot);
#endif
    if (drop) {
      Slice val = input->value();
      ValueID root_handle;
      uint32_t vlen;
      if (DecodeValueRef(val, &root_handle, &vlen)) {
        compact->dead_value_roots.push_back(root_handle);
      }
    }
    if (!drop) {
      // Open output file if necessary
      if (compact->builder == nullptr) {
        status = OpenCompactionOutputFile(compact);
        if (!status.ok()) {
          break;
        }
      }
      if (compact->builder->NumEntries() == 0) {
        compact->current_output()->smallest.DecodeFrom(key);
      }
      compact->current_output()->largest.DecodeFrom(key);
      compact->builder->Add(key, input->value());

      // Close output file if it is big enough
      if (compact->builder->FileSize() >=
          compact->compaction->MaxOutputFileSize()) {
        status = FinishCompactionOutputFile(compact, input);
        if (!status.ok()) {
          break;
        }
      }
    }

    input->Next();
  }

  if (status.ok() && shutting_down_.load(std::memory_order_acquire)) {
    status = Status::IOError("Deleting DB during compaction");
  }
  if (status.ok() && compact->builder != nullptr) {
    status = FinishCompactionOutputFile(compact, input);
  }
  if (status.ok()) {
    status = input->status();
  }
  delete input;
  input = nullptr;

  CompactionStats stats;
  stats.micros = env_->NowMicros() - start_micros - imm_micros;
  for (int which = 0; which < 2; which++) {
    for (int i = 0; i < compact->compaction->num_input_files(which); i++) {
      stats.bytes_read += compact->compaction->input(which, i)->file_size;
    }
  }
  for (size_t i = 0; i < compact->outputs.size(); i++) {
    stats.bytes_written += compact->outputs[i].file_size;
  }

  mutex_.Lock();
  for (ValueID root_handle : compact->dead_value_roots) {
    MarkValueHandleDeadLocked(root_handle);
  }

  physical_storage_bytes_written_ += stats.bytes_written;

  stats_[compact->compaction->level() + 1].Add(stats);

  if (status.ok()) {
    status = InstallCompactionResults(compact);
  }
  if (!status.ok()) {
    RecordBackgroundError(status);
  }
  VersionSet::LevelSummaryStorage tmp;
  Log(options_.info_log, "compacted to: %s", versions_->LevelSummary(&tmp));
  return status;
}
void DBImpl::BGWorkGC(void* db) {
  reinterpret_cast<DBImpl*>(db)->BackgroundGCCall();
}
void DBImpl::BackgroundGCCall() {
  NoteBackgroundActivity(kBackgroundActivityGC, true);
  MutexLock l(&mutex_);
  assert(background_gc_scheduled_);
  background_gc_running_ = true;
  Log(options_.info_log,
      "BackgroundGCCall begin: shutting_down=%d bg_error=%s",
      shutting_down_.load(std::memory_order_acquire),
      bg_error_.ToString().c_str());

  if (shutting_down_.load(std::memory_order_acquire)) {
  } else if (!bg_error_.ok()) {
  } else {
    BackgroundGC();
  }

  background_gc_running_ = false;
  background_gc_scheduled_ = false;
  Log(options_.info_log,
      "BackgroundGCCall done: shutting_down=%d bg_error=%s",
      shutting_down_.load(std::memory_order_acquire),
      bg_error_.ToString().c_str());
  MaybeScheduleCompaction();
  background_work_finished_signal_.SignalAll();
  NoteBackgroundActivity(kBackgroundActivityGC, false);
}
const double DBImpl::kGCThreshold = 0.2;

void DBImpl::BackgroundGC() {
  mutex_.AssertHeld();
  if (shutting_down_.load(std::memory_order_acquire) || !bg_error_.ok()) return;

  auto shutdown_requested = [this]() -> bool {
    return shutting_down_.load(std::memory_order_acquire) || !bg_error_.ok();
  };

  const uint64_t gc_start_micros = env_->NowMicros();
  GCTimingSample gc_timing;
  GCActivityOverlapTracker overlap_tracker(env_, &gc_timing);
  double best_ratio = kGCThreshold;
  const uint64_t victim_number =
      PickBestGCVictimLocked(segments_, kGCThreshold, 0, &best_ratio);

  gc_timing.pick_victim_micros = env_->NowMicros() - gc_start_micros;
  if (victim_number == 0) {
    Log(options_.info_log, "BackgroundGC: no candidate");
    return;
  }

  auto victim_it = segments_.find(victim_number);
  if (victim_it == segments_.end()) return;
  SegmentMeta victim = victim_it->second;  // snapshot metadata
  uint64_t next_prefetch_number = 0;
  uint64_t next_prefetch_payload_bytes = 0;
  {
    double ignored_ratio = kGCThreshold;
    next_prefetch_number =
        PickBestGCVictimLocked(segments_, kGCThreshold, victim_number,
                               &ignored_ratio);
    if (next_prefetch_number != 0) {
      auto next_it = segments_.find(next_prefetch_number);
      if (next_it != segments_.end()) {
        next_prefetch_payload_bytes = next_it->second.payload_bytes;
        if (next_prefetch_payload_bytes == 0 ||
            next_prefetch_payload_bytes > next_it->second.size_bytes) {
          next_prefetch_payload_bytes = 0;
          next_prefetch_number = 0;
        }
      } else {
        next_prefetch_number = 0;
      }
    }
  }
  const uint64_t live_count = victim.live.size() - victim.dead_slots;
  Log(options_.info_log,
      "BackgroundGC: compact segment #%llu dead=%llu total=%zu ratio=%.3f",
      (unsigned long long)victim_number,
      (unsigned long long)victim.dead_slots,
      victim.live.size(), best_ratio);

  static thread_local GCReadBuffer gc_read_buffer;
  static thread_local std::string gc_footer_buffer;
  static thread_local PackedValueSegmentRecords gc_packed_records;

  uint64_t new_segment_number = 0;
  WritableFile* out = nullptr;
  SegmentMeta new_meta;
  Status status = Status::OK();
  PackedValueSegmentRecords& packed = gc_packed_records;
  gc_footer_buffer.clear();
  packed.Clear();
  uint64_t payload_bytes = 0;
  int current_prefetch_slot = -1;
  uint64_t written_segment_bytes = 0;
  uint64_t installed_live_count = 0;
  uint64_t stale_live_count = 0;
  bool remove_new_segment = false;

  auto cleanup_new_segment_unlocked_locked = [&](const char* stage) {
    Log(options_.info_log,
        "BackgroundGC: abort at stage=%s victim=%llu new_segment=%llu shutdown=%d bg_error=%s",
        stage, (unsigned long long)victim_number,
        (unsigned long long)new_segment_number,
        shutting_down_.load(std::memory_order_acquire),
        bg_error_.ToString().c_str());
    if (out != nullptr) {
      WritableFile* file = out;
      out = nullptr;
      mutex_.Unlock();
      file->Close();
      delete file;
      if (new_segment_number != 0) {
        env_->RemoveFile(ValueLogFileName(dbname_, new_segment_number));
      }
      mutex_.Lock();
      overlap_tracker.Sample();
      return;
    }
    if (new_segment_number != 0) {
      mutex_.Unlock();
      env_->RemoveFile(ValueLogFileName(dbname_, new_segment_number));
      mutex_.Lock();
      overlap_tracker.Sample();
    }
  };

  auto abort_if_shutdown = [&](const char* stage) -> bool {
    if (!shutdown_requested()) {
      return false;
    }
    cleanup_new_segment_unlocked_locked(stage);
    return true;
  };

  if (live_count > 0) {
    payload_bytes = victim.payload_bytes;
    if (payload_bytes == 0 || payload_bytes > victim.size_bytes) {
      status = Status::Corruption("invalid sealed value segment payload size");
    }
  }
  gc_timing.victim_payload_bytes = payload_bytes;
  gc_timing.total_slots = victim.live.size();
  gc_timing.live_slots = live_count;

  if (abort_if_shutdown("after_pick_victim")) {
    return;
  }

  if (status.ok() && live_count > 0) {
    new_segment_number = versions_->NewFileNumber();
    new_meta.number = new_segment_number;
    new_meta.sealed = true;
    std::string new_fname = ValueLogFileName(dbname_, new_segment_number);
    Log(options_.info_log,
        "BackgroundGC stage=open_output victim=%llu new_segment=%llu payload_bytes=%llu live=%llu",
        (unsigned long long)victim_number,
        (unsigned long long)new_segment_number,
        (unsigned long long)payload_bytes,
        (unsigned long long)live_count);
    mutex_.Unlock();
    status = env_->NewWritableFile(new_fname, &out);
    mutex_.Lock();
    if (!status.ok()) {
      delete out;
      return;
    }
    overlap_tracker.Sample();

    if (abort_if_shutdown("after_open_output")) {
      return;
    }

    const uint64_t rewrite_start_micros = env_->NowMicros();
    mutex_.Unlock();

    CPUGCSegmentPackTiming cpu_pack_timing;
#if defined(LEVELDB_USE_CUDA)
    GPUGCSegmentPackTiming gpu_pack_timing;
#endif

    if (status.ok()) {
      Log(options_.info_log,
          "BackgroundGC stage=read_segment victim=%llu payload_bytes=%llu prefetch_candidate=%llu",
          (unsigned long long)victim_number,
          (unsigned long long)payload_bytes,
          (unsigned long long)next_prefetch_number);
      const uint64_t read_start_micros = env_->NowMicros();
      Slice payload_slice;
      uint64_t prefetch_wait_micros = 0;
      const bool allow_prefetch_wait =
          !GCPrefetchConflictsActive() && !shutting_down_.load(std::memory_order_acquire);
      bool prefetch_wait_suppressed_busy = false;
      Status prefetch_status =
          TryConsumeGCPrefetch(victim_number, payload_bytes,
                               allow_prefetch_wait, &payload_slice,
                               &current_prefetch_slot,
                               &prefetch_wait_micros,
                               &prefetch_wait_suppressed_busy);
      gc_timing.prefetch_wait_micros += prefetch_wait_micros;
      if (prefetch_wait_suppressed_busy) {
        gc_timing.prefetch_nowait_busy_count += 1;
      }
      if (prefetch_status.ok()) {
        gc_timing.prefetch_hit_count += 1;
        gc_timing.prefetch_bytes += payload_slice.size();
      } else {
        status = gc_read_buffer.Ensure(static_cast<size_t>(payload_bytes));
        if (status.ok()) {
          status = vlog_reader_->ReadExactRangeSequential(
              victim_number, 0, static_cast<size_t>(payload_bytes),
              gc_read_buffer.data, &payload_slice, &shutting_down_);
        }
      }
      gc_timing.read_segment_micros = env_->NowMicros() - read_start_micros;
      overlap_tracker.Sample();
      Log(options_.info_log,
          "BackgroundGC stage=read_segment_done victim=%llu status=%s bytes=%llu prefetch_wait_us=%llu",
          (unsigned long long)victim_number, status.ToString().c_str(),
          (unsigned long long)payload_slice.size(),
          (unsigned long long)prefetch_wait_micros);
      if (status.ok()) {
        gc_timing.bytes_read += payload_slice.size();
        if (!shutdown_requested() && next_prefetch_number != 0 &&
            next_prefetch_payload_bytes != 0) {
          bool prefetch_skipped_busy = false;
          StartGCSegmentPrefetch(vlog_reader_, next_prefetch_number,
                                 next_prefetch_payload_bytes,
                                 current_prefetch_slot,
                                 &prefetch_skipped_busy);
          if (prefetch_skipped_busy) {
            gc_timing.prefetch_skip_busy_count += 1;
          }
        }
        if (shutdown_requested()) {
          status = Status::IOError("shutdown requested during GC read");
        }
#if defined(LEVELDB_USE_CUDA)
        if (status.ok()) {
          Log(options_.info_log,
              "BackgroundGC stage=gpu_pack victim=%llu payload_bytes=%llu live=%llu",
              (unsigned long long)victim_number,
              (unsigned long long)payload_slice.size(),
              (unsigned long long)live_count);
          status = GPUCompactValueSegmentRecords(
              payload_slice.data(), payload_slice.size(), victim.offsets.data(),
              victim.live.data(), victim.offsets.size(), &packed,
              &gpu_pack_timing);
        }
        if (status.ok()) {
          gc_timing.gpu_pack_count = 1;
          gc_timing.pack_prepare_micros += gpu_pack_timing.host_prepare_micros;
          gc_timing.host_alloc_micros += gpu_pack_timing.host_alloc_micros;
          gc_timing.device_alloc_micros += gpu_pack_timing.device_alloc_micros;
          gc_timing.gpu_h2d_micros += gpu_pack_timing.h2d_micros;
          gc_timing.gpu_select_micros += gpu_pack_timing.select_live_micros;
          gc_timing.gpu_scan_micros += gpu_pack_timing.scan_micros;
          gc_timing.gpu_pack_micros += gpu_pack_timing.pack_kernel_micros;
          gc_timing.gpu_d2h_micros += gpu_pack_timing.d2h_micros;
          gc_timing.gpu_finalize_micros += gpu_pack_timing.host_finalize_micros;
          Log(options_.info_log,
              "BackgroundGC stage=gpu_pack_done victim=%llu packed_bytes=%llu",
              (unsigned long long)victim_number,
              (unsigned long long)packed.PackedRecordsSize());
        }
        if (!status.ok()) {
          Log(options_.info_log,
              "BackgroundGC: GPU pack failed for segment #%llu: %s; "
              "falling back to CPU bulk pack",
              (unsigned long long)victim_number, status.ToString().c_str());
          gc_timing.gpu_fallback_count = 1;
          Log(options_.info_log,
              "BackgroundGC stage=cpu_pack_fallback victim=%llu payload_bytes=%llu",
              (unsigned long long)victim_number,
              (unsigned long long)payload_slice.size());
          status = PackLiveSegmentRecordsCPU(payload_slice, victim.offsets,
                                             victim.live, &packed,
                                             &cpu_pack_timing);
        }
#else
        if (status.ok()) {
          Log(options_.info_log,
              "BackgroundGC stage=cpu_pack victim=%llu payload_bytes=%llu",
              (unsigned long long)victim_number,
              (unsigned long long)payload_slice.size());
          status = PackLiveSegmentRecordsCPU(payload_slice, victim.offsets,
                                             victim.live, &packed,
                                             &cpu_pack_timing);
        }
#endif
      }
    }
    if (status.ok() && cpu_pack_timing.total_micros != 0) {
      gc_timing.cpu_pack_micros += cpu_pack_timing.total_micros;
      Log(options_.info_log,
          "BackgroundGC stage=cpu_pack_done victim=%llu packed_bytes=%llu",
          (unsigned long long)victim_number,
          (unsigned long long)packed.PackedRecordsSize());
    }
    if (status.ok() && packed.source_slots.size() != live_count) {
      status = Status::Corruption("packed live slot count mismatch");
    }
    std::vector<uint32_t> new_key_sizes;
    std::vector<uint32_t> new_value_sizes;
    if (status.ok()) {
      if (shutdown_requested()) {
        status = Status::IOError("shutdown requested before GC metadata rebuild");
      }
    }
    if (status.ok()) {
      const uint64_t meta_start_micros = env_->NowMicros();
      const Slice packed_slice = packed.PackedRecordsSlice();
      new_meta.offsets = packed.output_offsets;
      new_meta.live.assign(new_meta.offsets.size(), 1);
      new_meta.roots.reserve(new_meta.offsets.size());
      new_key_sizes.reserve(new_meta.offsets.size());
      new_value_sizes.reserve(new_meta.offsets.size());
      for (uint64_t off : new_meta.offsets) {
        if (off + kValueSegmentRecordHeaderSize > packed_slice.size()) {
          status = Status::Corruption("packed record header out of bounds");
          break;
        }
        const char* header = packed_slice.data() + off;
        new_meta.roots.push_back(DecodeFixed64(header));
        new_key_sizes.push_back(DecodeFixed32(header + 8));
        new_value_sizes.push_back(DecodeFixed32(header + 12));
      }
      gc_timing.meta_rebuild_micros = env_->NowMicros() - meta_start_micros;
      gc_timing.packed_payload_bytes = packed.PackedRecordsSize();
      Log(options_.info_log,
          "BackgroundGC stage=meta_rebuild_done victim=%llu new_segment=%llu records=%llu status=%s",
          (unsigned long long)victim_number,
          (unsigned long long)new_segment_number,
          (unsigned long long)new_meta.offsets.size(),
          status.ToString().c_str());
    }
    if (status.ok() && packed.PackedRecordsSize() != 0) {
      Log(options_.info_log,
          "BackgroundGC stage=append_payload victim=%llu new_segment=%llu bytes=%llu",
          (unsigned long long)victim_number,
          (unsigned long long)new_segment_number,
          (unsigned long long)packed.PackedRecordsSize());
      const uint64_t append_start_micros = env_->NowMicros();
      const Slice packed_slice = packed.PackedRecordsSlice();
      status = out->Append(packed_slice);
      gc_timing.append_micros = env_->NowMicros() - append_start_micros;
      if (status.ok()) {
        new_meta.size_bytes = packed_slice.size();
        new_meta.payload_bytes = packed_slice.size();
        gc_timing.file_write_micros += gc_timing.append_micros;
        gc_timing.file_write_bytes += packed_slice.size();
        gc_timing.bytes_written += packed_slice.size();
      }
      Log(options_.info_log,
          "BackgroundGC stage=append_payload_done victim=%llu new_segment=%llu status=%s",
          (unsigned long long)victim_number,
          (unsigned long long)new_segment_number,
          status.ToString().c_str());
    }
    overlap_tracker.Sample();
    gc_timing.rewrite_live_micros = env_->NowMicros() - rewrite_start_micros;

    if (status.ok()) {
      if (shutdown_requested()) {
        status = Status::IOError("shutdown requested before GC footer");
      }
    }
    if (status.ok()) {
      Log(options_.info_log,
          "BackgroundGC stage=append_footer victim=%llu new_segment=%llu",
          (unsigned long long)victim_number,
          (unsigned long long)new_segment_number);
      const uint64_t footer_start_micros = env_->NowMicros();
      std::string& footer = gc_footer_buffer;
      status = BuildValueSegmentFooterV2(new_meta.offsets, new_meta.roots,
                                         new_key_sizes, new_value_sizes,
                                         new_meta.size_bytes, &footer);
      if (status.ok()) {
        status = out->Append(footer);
      }
      gc_timing.footer_micros = env_->NowMicros() - footer_start_micros;
      if (status.ok()) {
        new_meta.size_bytes += footer.size();
        written_segment_bytes = new_meta.size_bytes;
        gc_timing.file_write_micros += gc_timing.footer_micros;
        gc_timing.file_write_bytes += footer.size();
      }
      overlap_tracker.Sample();
      Log(options_.info_log,
          "BackgroundGC stage=append_footer_done victim=%llu new_segment=%llu status=%s",
          (unsigned long long)victim_number,
          (unsigned long long)new_segment_number,
          status.ToString().c_str());
    }
    if (status.ok()) {
      Log(options_.info_log,
          "BackgroundGC stage=close_output victim=%llu new_segment=%llu",
          (unsigned long long)victim_number,
          (unsigned long long)new_segment_number);
      const uint64_t sync_start_micros = env_->NowMicros();
      // Relaxed background sync policy: skip Sync() for GC output segments.
      status = out->Close();
      gc_timing.sync_close_micros = env_->NowMicros() - sync_start_micros;
      Log(options_.info_log,
          "BackgroundGC stage=close_output_done victim=%llu new_segment=%llu status=%s",
          (unsigned long long)victim_number,
          (unsigned long long)new_segment_number,
          status.ToString().c_str());
    }
    delete out;
    out = nullptr;
    mutex_.Lock();
    overlap_tracker.Sample();

    if (!status.ok()) {
      mutex_.Unlock();
      env_->RemoveFile(ValueLogFileName(dbname_, new_segment_number));
      mutex_.Lock();
      overlap_tracker.Sample();
      Log(options_.info_log,
          "BackgroundGC: cleanup after failure victim=%llu new_segment=%llu status=%s",
          (unsigned long long)victim_number,
          (unsigned long long)new_segment_number,
          status.ToString().c_str());
      return;
    }

    if (abort_if_shutdown("after_close_before_install")) {
      return;
    }
  }

  if (!status.ok()) {
    return;
  }

  if (abort_if_shutdown("before_install")) {
    return;
  }

  Log(options_.info_log,
      "BackgroundGC stage=install victim=%llu new_segment=%llu live_count=%llu",
      (unsigned long long)victim_number,
      (unsigned long long)new_segment_number,
      (unsigned long long)live_count);
  const uint64_t install_start_micros = env_->NowMicros();
  if (live_count > 0) {
    segments_[new_segment_number] = std::move(new_meta);
    SegmentMeta& meta = segments_[new_segment_number];
    const Slice packed_slice = packed.PackedRecordsSlice();
    const uint64_t root_recheck_start_micros = env_->NowMicros();
    for (uint32_t slot = 0; slot < meta.roots.size(); ++slot) {
      const uint64_t off = meta.offsets[slot];
      const char* header = packed_slice.data() + off;
      const ValueID root = DecodeFixed64(header);
      const uint32_t key_len = DecodeFixed32(header + 8);
      const uint32_t value_len = DecodeFixed32(header + 12);
      const uint32_t old_slot = static_cast<uint32_t>(packed.source_slots[slot]);
      if (root >= root_index_.size()) root_index_.resize(root + 1);
      RootLocation& loc = root_index_[root];
      if (loc.segment == static_cast<uint32_t>(victim_number) &&
          loc.slot == old_slot) {
        loc.segment = static_cast<uint32_t>(new_segment_number);
        loc.slot = slot;
        loc.key_len = key_len;
        loc.value_len = value_len;
        loc.record_offset = off;
        loc.value_offset = off + kValueSegmentRecordHeaderSize + key_len;
        ++installed_live_count;
      } else {
        meta.live[slot] = 0;
        ++meta.dead_slots;
        ++stale_live_count;
      }
    }
    gc_timing.root_recheck_micros = env_->NowMicros() - root_recheck_start_micros;
    if (installed_live_count == 0) {
      segments_.erase(new_segment_number);
      remove_new_segment = true;
    }
  }

  segments_.erase(victim_number);
  vlog_reader_->EvictFile(victim_number);
  gc_timing.install_micros = env_->NowMicros() - install_start_micros;
  overlap_tracker.Sample();
  Log(options_.info_log,
      "BackgroundGC stage=install_done victim=%llu new_segment=%llu installed=%llu stale=%llu remove_new=%d",
      (unsigned long long)victim_number,
      (unsigned long long)new_segment_number,
      (unsigned long long)installed_live_count,
      (unsigned long long)stale_live_count,
      remove_new_segment ? 1 : 0);

  mutex_.Unlock();
  Log(options_.info_log,
      "BackgroundGC stage=delete_old_files victim=%llu new_segment=%llu remove_new=%d",
      (unsigned long long)victim_number,
      (unsigned long long)new_segment_number,
      remove_new_segment ? 1 : 0);
  const uint64_t delete_start_micros = env_->NowMicros();
  env_->RemoveFile(ValueLogFileName(dbname_, victim_number));
  if (remove_new_segment) {
    env_->RemoveFile(ValueLogFileName(dbname_, new_segment_number));
  }
  gc_timing.delete_old_micros = env_->NowMicros() - delete_start_micros;
  mutex_.Lock();
  overlap_tracker.Sample();

  gc_timing.total_micros = env_->NowMicros() - gc_start_micros;
  gc_timing.bytes_read = payload_bytes;
  gc_timing.bytes_written = written_segment_bytes;
  gc_timing.moved_live_values = installed_live_count;
  gc_timing.stale_live_values = stale_live_count;
  physical_storage_bytes_written_ += written_segment_bytes;
  RecordGCTiming(gc_timing);

  Log(options_.info_log,
      "BackgroundGC: reclaimed segment #%llu, moved %llu live values"
      " (stale_skipped=%llu)",
      (unsigned long long)victim_number,
      (unsigned long long)installed_live_count,
      (unsigned long long)stale_live_count);
}

namespace {

struct IterState {
  port::Mutex* const mu;
  Version* const version GUARDED_BY(mu);
  MemTable* const mem GUARDED_BY(mu);
  MemTable* const imm GUARDED_BY(mu);

  IterState(port::Mutex* mutex, MemTable* mem, MemTable* imm, Version* version)
      : mu(mutex), version(version), mem(mem), imm(imm) {}
};

static void CleanupIteratorState(void* arg1, void* arg2) {
  IterState* state = reinterpret_cast<IterState*>(arg1);
  state->mu->Lock();
  state->mem->Unref();
  if (state->imm != nullptr) state->imm->Unref();
  state->version->Unref();
  state->mu->Unlock();
  delete state;
}

}  // anonymous namespace

Iterator* DBImpl::NewInternalIterator(const ReadOptions& options,
                                      SequenceNumber* latest_snapshot,
                                      uint32_t* seed) {
  mutex_.Lock();
  *latest_snapshot = versions_->LastSequence();

  // Collect together all needed child iterators
  std::vector<Iterator*> list;
  list.push_back(mem_->NewIterator());
  mem_->Ref();
  if (imm_ != nullptr) {
    list.push_back(imm_->NewIterator());
    imm_->Ref();
  }
  versions_->current()->AddIterators(options, &list);
  Iterator* internal_iter =
      NewMergingIterator(&internal_comparator_, &list[0], list.size());
  versions_->current()->Ref();

  IterState* cleanup = new IterState(&mutex_, mem_, imm_, versions_->current());
  internal_iter->RegisterCleanup(CleanupIteratorState, cleanup, nullptr);

  *seed = ++seed_;
  mutex_.Unlock();
  return internal_iter;
}

Iterator* DBImpl::TEST_NewInternalIterator() {
  SequenceNumber ignored;
  uint32_t ignored_seed;
  return NewInternalIterator(ReadOptions(), &ignored, &ignored_seed);
}

int64_t DBImpl::TEST_MaxNextLevelOverlappingBytes() {
  MutexLock l(&mutex_);
  return versions_->MaxNextLevelOverlappingBytes();
}

Iterator* DBImpl::NewIterator(const ReadOptions& options) {
  SequenceNumber latest_snapshot;
  uint32_t seed;
  Iterator* iter = NewInternalIterator(options, &latest_snapshot, &seed);
  return NewDBIterator(this, user_comparator(), iter,
                       (options.snapshot != nullptr
                            ? static_cast<const SnapshotImpl*>(options.snapshot)
                                  ->sequence_number()
                            : latest_snapshot),
                       seed);
}

void DBImpl::RecordReadSample(Slice key) {
  MutexLock l(&mutex_);
  if (versions_->current()->RecordReadSample(key)) {
    MaybeScheduleCompaction();
  }
}

const Snapshot* DBImpl::GetSnapshot() {
  MutexLock l(&mutex_);
  return snapshots_.New(versions_->LastSequence());
}

void DBImpl::ReleaseSnapshot(const Snapshot* snapshot) {
  MutexLock l(&mutex_);
  snapshots_.Delete(static_cast<const SnapshotImpl*>(snapshot));
}

// Convenience methods
Status DBImpl::Put(const WriteOptions& o, const Slice& key, const Slice& val) {
  return DB::Put(o, key, val);
}

Status DBImpl::Delete(const WriteOptions& options, const Slice& key) {
  return DB::Delete(options, key);
}

Status DBImpl::Write(const WriteOptions& options, WriteBatch* updates) {
  Writer w(&mutex_);
  w.batch = updates;
  w.sync = options.sync;
  w.done = false;

  MutexLock l(&mutex_);
  writers_.push_back(&w);
  while (!w.done && &w != writers_.front()) {
    w.cv.Wait();
  }
  if (w.done) return w.status;

  Status status = MakeRoomForWrite(updates == nullptr);
  uint64_t last_sequence = versions_->LastSequence();
  Writer* last_writer = &w;

  if (status.ok() && updates != nullptr) {
    size_t bytes = 0;
    WriteBatch* write_batch = BuildBatchGroup(&last_writer, &bytes);
    WriteBatchInternal::SetSequence(write_batch, last_sequence + 1);
    last_sequence += WriteBatchInternal::Count(write_batch);

    uint64_t logical_user_bytes = 0;
    status = CountLogicalUserBytesInWriteBatch(write_batch, &logical_user_bytes);

    if (status.ok() && vlogfile_ == nullptr) {
      status = OpenNewActiveSegmentLocked();
    }

    uint32_t segment_number = 0;
    uint64_t file_base = 0;
    uint64_t starting_root_id = 0;
    WritableFile* active_file = vlogfile_;
    if (status.ok()) {
      auto it = segments_.find(vlogfile_number_);
      if (it == segments_.end()) {
        status = Status::Corruption("missing active segment meta");
      } else {
        segment_number = static_cast<uint32_t>(vlogfile_number_);
        file_base = it->second.size_bytes;
        starting_root_id = next_root_id_;
      }
    }

    std::string segment_buffer;
    std::vector<uint64_t> new_offsets;
    std::vector<uint64_t> new_value_offsets;
    std::vector<uint32_t> new_key_sizes;
    std::vector<uint32_t> new_value_sizes;
    std::vector<uint64_t> new_roots;
    uint32_t separated_count = 0;
    segment_buffer.reserve(bytes);
    new_offsets.reserve(WriteBatchInternal::Count(write_batch));
    new_value_offsets.reserve(WriteBatchInternal::Count(write_batch));
    new_key_sizes.reserve(WriteBatchInternal::Count(write_batch));
    new_value_sizes.reserve(WriteBatchInternal::Count(write_batch));
    new_roots.reserve(WriteBatchInternal::Count(write_batch));

    if (status.ok()) {
      mutex_.Unlock();
      status = WriteBatchInternal::InsertIntoValueSegments(
          write_batch, mem_, starting_root_id, file_base,
          value_sep_threshold_, &segment_buffer, &new_offsets,
          &new_value_offsets, &new_key_sizes, &new_value_sizes, &new_roots,
          &separated_count);

      bool sync_error = false;
      if (status.ok() && !segment_buffer.empty()) {
        status = active_file->Append(segment_buffer);
      }
      if (status.ok() && options.sync) {
        status = active_file->Sync();
        if (!status.ok()) sync_error = true;
      }
      mutex_.Lock();

      if (status.ok()) {
        SegmentMeta& meta = segments_[segment_number];
        const uint32_t base_slot = static_cast<uint32_t>(meta.offsets.size());
        for (size_t i = 0; i < new_offsets.size(); ++i) {
          meta.offsets.push_back(new_offsets[i]);
          meta.roots.push_back(new_roots[i]);
          meta.live.push_back(1);
          const ValueID root_id = new_roots[i];
          if (root_id >= root_index_.size()) root_index_.resize(root_id + 1);
          RootLocation& loc = root_index_[root_id];
          loc.segment = segment_number;
          loc.slot = base_slot + static_cast<uint32_t>(i);
          loc.key_len = new_key_sizes[i];
          loc.value_len = new_value_sizes[i];
          loc.record_offset = new_offsets[i];
          loc.value_offset = new_value_offsets[i];
        }
        meta.size_bytes += segment_buffer.size();
        meta.payload_bytes += segment_buffer.size();
        vlog_head_ = meta.size_bytes;
        if (!new_roots.empty()) next_root_id_ = new_roots.back() + 1;
        logical_user_bytes_written_ += logical_user_bytes;
        physical_storage_bytes_written_ += segment_buffer.size();
      }
      if (sync_error) {
        RecordBackgroundError(status);
      }
    }

    if (status.ok() && vlogfile_ != nullptr) {
      auto it = segments_.find(vlogfile_number_);
      if (it != segments_.end() && it->second.size_bytes >= vlog_max_file_size_) {
        status = SealActiveSegmentLocked();
      }
    }

    if (write_batch == tmp_batch_) tmp_batch_->Clear();
    versions_->SetLastSequence(last_sequence);
  }

  while (true) {
    Writer* ready = writers_.front();
    writers_.pop_front();
    if (ready != &w) {
      ready->status = status;
      ready->done = true;
      ready->cv.Signal();
    }
    if (ready == last_writer) break;
  }
  if (!writers_.empty()) writers_.front()->cv.Signal();
  return status;
}

// REQUIRES: Writer list must be non-empty
// REQUIRES: First writer must have a non-null batch
WriteBatch* DBImpl::BuildBatchGroup(Writer** last_writer, size_t* total_bytes) {
  mutex_.AssertHeld();
  assert(!writers_.empty());
  Writer* first = writers_.front();
  WriteBatch* result = first->batch;
  assert(result != nullptr);

  size_t size = WriteBatchInternal::ByteSize(first->batch);

  size_t max_size = 1 << 20;
  if (size <= (128 << 10)) {
    max_size = size + (128 << 10);
  }

  *last_writer = first;
  auto iter = writers_.begin();
  ++iter;
  for (; iter != writers_.end(); ++iter) {
    Writer* w = *iter;
    if (w->sync && !first->sync) break;

    if (w->batch != nullptr) {
      size_t this_bytes = WriteBatchInternal::ByteSize(w->batch);
      if (size + this_bytes > max_size) break;

      if (result == first->batch) {
        result = tmp_batch_;
        assert(WriteBatchInternal::Count(result) == 0);
        WriteBatchInternal::Append(result, first->batch);
      }
      WriteBatchInternal::Append(result, w->batch);
      size += this_bytes;
    }
    *last_writer = w;
  }

  if (total_bytes) *total_bytes = size;
  return result;
}

// REQUIRES: mutex_ is held
// REQUIRES: this thread is currently at the front of the writer queue
Status DBImpl::MakeRoomForWrite(bool force) {
  mutex_.AssertHeld();
  assert(!writers_.empty());
  bool allow_delay = !force;
  Status s;

  while (true) {
    if (!bg_error_.ok()) {
      s = bg_error_;
      break;
    } else if (allow_delay &&
               versions_->NumLevelFiles(0) >= config::kL0_SlowdownWritesTrigger) {
      mutex_.Unlock();
      env_->SleepForMicroseconds(1000);
      allow_delay = false;
      mutex_.Lock();
               } else if (!force &&
                          (mem_->ApproximateMemoryUsage() <= options_.write_buffer_size)) {
                 // There is room in current memtable
                 break;
                          } else if (imm_ != nullptr) {
                            Log(options_.info_log, "Current memtable full; waiting...\n");
                            background_work_finished_signal_.Wait();
                          } else if (versions_->NumLevelFiles(0) >= config::kL0_StopWritesTrigger) {
                            Log(options_.info_log, "Too many L0 files; waiting...\n");
                            background_work_finished_signal_.Wait();
                          } else {
                            imm_ = mem_;
                            has_imm_.store(true, std::memory_order_release);

                            mem_ = new MemTable(internal_comparator_);
                            mem_->Ref();

                            force = false;
                            MaybeScheduleCompaction();
                          }
  }
  return s;
}

bool DBImpl::GetProperty(const Slice& property, std::string* value) {
  value->clear();

  MutexLock l(&mutex_);
  Slice in = property;
  Slice prefix("leveldb.");
  if (!in.starts_with(prefix)) return false;
  in.remove_prefix(prefix.size());

  auto CollectStorageStatsLocked = [&](uint64_t* sstable_bytes,
                                       uint64_t* vlog_bytes) {
    *sstable_bytes = 0;
    *vlog_bytes = 0;
    for (int level = 0; level < config::kNumLevels; ++level) {
      *sstable_bytes += versions_->NumLevelBytes(level);
    }
    for (const auto& entry : segments_) {
      *vlog_bytes += entry.second.size_bytes;
    }
  };

  if (in == "sep-value-cache") {
    const uint64_t tls_hits =
        separated_value_cache_tls_hits_.load(std::memory_order_relaxed);
    const uint64_t shared_hits =
        separated_value_cache_shared_hits_.load(std::memory_order_relaxed);
    const uint64_t inserts =
        separated_value_cache_inserts_.load(std::memory_order_relaxed);
    const size_t charge =
        separated_value_cache_ != nullptr ? separated_value_cache_->TotalCharge() : 0;
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "enabled=%d tls_hits=%llu shared_hits=%llu inserts=%llu charge_mb=%.2f max_value_len=%zu",
                  separated_value_cache_ != nullptr ? 1 : 0,
                  static_cast<unsigned long long>(tls_hits),
                  static_cast<unsigned long long>(shared_hits),
                  static_cast<unsigned long long>(inserts),
                  static_cast<double>(charge) / 1048576.0,
                  separated_value_cache_max_value_len_);
    *value = buf;
    return true;
  } else if (in.starts_with("num-files-at-level")) {
    in.remove_prefix(strlen("num-files-at-level"));
    uint64_t level;
    bool ok = ConsumeDecimalNumber(&in, &level) && in.empty();
    if (!ok || level >= config::kNumLevels) {
      return false;
    } else {
      char buf[100];
      std::snprintf(buf, sizeof(buf), "%d",
                    versions_->NumLevelFiles(static_cast<int>(level)));
      *value = buf;
      return true;
    }
  } else if (in == "stats") {
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "                               Compactions\n"
                  "Level  Files Size(MB) Time(sec) Read(MB) Write(MB)\n"
                  "--------------------------------------------------\n");
    value->append(buf);
    for (int level = 0; level < config::kNumLevels; level++) {
      int files = versions_->NumLevelFiles(level);
      if (stats_[level].micros > 0 || files > 0) {
        std::snprintf(buf, sizeof(buf), "%3d %8d %8.0f %9.0f %8.0f %9.0f\n",
                      level, files, versions_->NumLevelBytes(level) / 1048576.0,
                      stats_[level].micros / 1e6,
                      stats_[level].bytes_read / 1048576.0,
                      stats_[level].bytes_written / 1048576.0);
        value->append(buf);
      }
    }

    uint64_t sstable_bytes = 0;
    uint64_t vlog_bytes = 0;
    CollectStorageStatsLocked(&sstable_bytes, &vlog_bytes);
    const uint64_t logical_written = logical_user_bytes_written_;
    const uint64_t physical_written = physical_storage_bytes_written_;
    const uint64_t flush_bytes = flush_output_bytes_;
    const uint64_t flush_micros = flush_total_micros_;
    const uint64_t flush_count = flush_count_;

    LogicalLiveDataStats live_stats;
    mutex_.Unlock();
    const Status live_status = ScanLogicalLiveUserData(this, &live_stats);
    mutex_.Lock();

    const uint64_t total_storage_bytes = sstable_bytes + vlog_bytes;
    const double write_amp = SafeRatio(physical_written, logical_written);
    const double flush_throughput_mb_s =
        flush_micros == 0
            ? 0.0
            : (static_cast<double>(flush_bytes) / 1048576.0) /
                  (static_cast<double>(flush_micros) / 1e6);

    value->append("\nAmplification\n");
    value->append("-------------\n");
    if (live_status.ok()) {
      const double space_amp = SafeRatio(total_storage_bytes, live_stats.LogicalBytes());
      std::snprintf(buf, sizeof(buf),
                    "Space amplification: %.4f\n"
                    "  storage bytes: %.2f MB (sstables=%.2f MB, vlog=%.2f MB)\n"
                    "  live logical bytes: %.2f MB (entries=%llu, keys=%.2f MB, values=%.2f MB)\n",
                    space_amp, total_storage_bytes / 1048576.0,
                    sstable_bytes / 1048576.0, vlog_bytes / 1048576.0,
                    live_stats.LogicalBytes() / 1048576.0,
                    static_cast<unsigned long long>(live_stats.entries),
                    live_stats.key_bytes / 1048576.0,
                    live_stats.value_bytes / 1048576.0);
    } else {
      std::snprintf(buf, sizeof(buf),
                    "Space amplification: unavailable (%s)\n"
                    "  storage bytes: %.2f MB (sstables=%.2f MB, vlog=%.2f MB)\n",
                    live_status.ToString().c_str(), total_storage_bytes / 1048576.0,
                    sstable_bytes / 1048576.0, vlog_bytes / 1048576.0);
    }
    value->append(buf);
    std::snprintf(buf, sizeof(buf),
                  "Write amplification: %.4f\n"
                  "  logical user bytes written: %.2f MB\n"
                  "  physical storage bytes written: %.2f MB\n",
                  write_amp, logical_written / 1048576.0,
                  physical_written / 1048576.0);
    value->append(buf);

    value->append("\nFlush\n");
    value->append("-----\n");
    std::snprintf(buf, sizeof(buf),
                  "Flush count: %llu\n"
                  "Flush output bytes: %.2f MB\n"
                  "Flush time: %.3f sec\n"
                  "Flush throughput: %.2f MB/s\n",
                  static_cast<unsigned long long>(flush_count),
                  flush_bytes / 1048576.0, flush_micros / 1e6,
                  flush_throughput_mb_s);
    value->append(buf);
    return true;
  } else if (in == "space-amplification") {
    uint64_t sstable_bytes = 0;
    uint64_t vlog_bytes = 0;
    CollectStorageStatsLocked(&sstable_bytes, &vlog_bytes);
    const uint64_t total_storage_bytes = sstable_bytes + vlog_bytes;

    LogicalLiveDataStats live_stats;
    mutex_.Unlock();
    const Status live_status = ScanLogicalLiveUserData(this, &live_stats);
    mutex_.Lock();
    if (!live_status.ok()) return false;

    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "%.6f storage_mb=%.2f logical_mb=%.2f sstable_mb=%.2f vlog_mb=%.2f entries=%llu",
                  SafeRatio(total_storage_bytes, live_stats.LogicalBytes()),
                  total_storage_bytes / 1048576.0,
                  live_stats.LogicalBytes() / 1048576.0,
                  sstable_bytes / 1048576.0, vlog_bytes / 1048576.0,
                  static_cast<unsigned long long>(live_stats.entries));
    value->append(buf);
    return true;
  } else if (in == "write-amplification") {
    const double write_amp =
        SafeRatio(physical_storage_bytes_written_, logical_user_bytes_written_);
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "%.6f logical_mb=%.2f physical_mb=%.2f",
                  write_amp, logical_user_bytes_written_ / 1048576.0,
                  physical_storage_bytes_written_ / 1048576.0);
    value->append(buf);
    return true;
  } else if (in == "flush-throughput") {
    const double flush_throughput_mb_s =
        flush_total_micros_ == 0
            ? 0.0
            : (static_cast<double>(flush_output_bytes_) / 1048576.0) /
                  (static_cast<double>(flush_total_micros_) / 1e6);
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "%.6f flushes=%llu output_mb=%.2f time_sec=%.3f",
                  flush_throughput_mb_s,
                  static_cast<unsigned long long>(flush_count_),
                  flush_output_bytes_ / 1048576.0, flush_total_micros_ / 1e6);
    value->append(buf);
    return true;
  } else if (in == "sstables") {
    *value = versions_->current()->DebugString();
    return true;
  } else if (in == "core-timing") {
    *value = FormatCoreTimingStats();
    return true;
  } else if (in == "approximate-memory-usage") {
    size_t total_usage = options_.block_cache->TotalCharge();
    if (mem_) {
      total_usage += mem_->ApproximateMemoryUsage();
    }
    if (imm_) {
      total_usage += imm_->ApproximateMemoryUsage();
    }
    char buf[50];
    std::snprintf(buf, sizeof(buf), "%llu",
                  static_cast<unsigned long long>(total_usage));
    value->append(buf);
    return true;
  }

  return false;
}

void DBImpl::GetApproximateSizes(const Range* range, int n, uint64_t* sizes) {
  // TODO(opt): better implementation
  MutexLock l(&mutex_);
  Version* v = versions_->current();
  v->Ref();

  for (int i = 0; i < n; i++) {
    // Convert user_key into a corresponding internal key.
    InternalKey k1(range[i].start, kMaxSequenceNumber, kValueTypeForSeek);
    InternalKey k2(range[i].limit, kMaxSequenceNumber, kValueTypeForSeek);
    uint64_t start = versions_->ApproximateOffsetOf(v, k1);
    uint64_t limit = versions_->ApproximateOffsetOf(v, k2);
    sizes[i] = (limit >= start ? limit - start : 0);
  }

  v->Unref();
}

// Default implementations of convenience methods that subclasses of DB
// can call if they wish
Status DB::Put(const WriteOptions& opt, const Slice& key, const Slice& value) {
  WriteBatch batch;
  batch.Put(key, value);
  return Write(opt, &batch);
}

Status DB::Delete(const WriteOptions& opt, const Slice& key) {
  WriteBatch batch;
  batch.Delete(key);
  return Write(opt, &batch);
}

DB::~DB() = default;

Status DB::Open(const Options& options, const std::string& dbname, DB** dbptr) {
  *dbptr = nullptr;

  DBImpl* impl = new DBImpl(options, dbname);
  impl->mutex_.Lock();

  VersionEdit edit;
  bool save_manifest = false;
  Status s = impl->Recover(&edit, &save_manifest);

  // --- 原版：保证 log_/mem_ 存在（MakeRoomForWrite 还依赖它们） ---
  if (s.ok() && impl->mem_ == nullptr) {
    uint64_t new_log_number = impl->versions_->NewFileNumber();
    WritableFile* lfile = nullptr;
    s = options.env->NewWritableFile(LogFileName(dbname, new_log_number), &lfile);
    if (s.ok()) {
      edit.SetLogNumber(new_log_number);
      impl->logfile_ = lfile;
      impl->logfile_number_ = new_log_number;
      impl->log_ = new log::Writer(lfile);
      impl->mem_ = new MemTable(impl->internal_comparator_);
      impl->mem_->Ref();
    }
  }

  if (s.ok() && save_manifest) {
    edit.SetPrevLogNumber(0);
    edit.SetLogNumber(impl->logfile_number_);
    s = impl->versions_->LogAndApply(&edit, &impl->mutex_);
  }

  if (s.ok()) {
    impl->RemoveObsoleteFiles();
    impl->MaybeScheduleCompaction();
  }

  impl->mutex_.Unlock();

  if (s.ok()) {
    assert(impl->mem_ != nullptr);
    *dbptr = impl;
  } else {
    delete impl;
  }
  return s;
}

Snapshot::~Snapshot() = default;

Status DestroyDB(const std::string& dbname, const Options& options) {
  Env* env = options.env;
  std::vector<std::string> filenames;
  Status result = env->GetChildren(dbname, &filenames);
  if (!result.ok()) {
    // Ignore error in case directory does not exist
    return Status::OK();
  }

  FileLock* lock;
  const std::string lockname = LockFileName(dbname);
  result = env->LockFile(lockname, &lock);
  if (result.ok()) {
    uint64_t number;
    FileType type;
    for (size_t i = 0; i < filenames.size(); i++) {
      if (ParseFileName(filenames[i], &number, &type) &&
          type != kDBLockFile) {  // Lock file will be deleted at end
        Status del = env->RemoveFile(dbname + "/" + filenames[i]);
        if (result.ok() && !del.ok()) {
          result = del;
        }
      }
    }
    env->UnlockFile(lock);  // Ignore error since state is already gone
    env->RemoveFile(lockname);
    env->RemoveDir(dbname);  // Ignore error in case dir contains other files
  }
  return result;
}

}  // namespace leveldb
