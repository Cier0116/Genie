#pragma once

#include <cstdint>
#include <string>

namespace leveldb {

struct GPUFlushTimingSample {
  uint64_t total_micros = 0;
  uint64_t marshal_micros = 0;
  uint64_t grow_micros = 0;
  uint64_t marshal_pack_micros = 0;
  uint64_t upload_micros = 0;
  uint64_t upload_wait_micros = 0;
  uint64_t layout_micros = 0;
  uint64_t encode_micros = 0;
  uint64_t encode_wait_micros = 0;
  uint64_t encode_setup_micros = 0;
  uint64_t encode_plan_micros = 0;
  uint64_t encode_plan_copy_micros = 0;
  uint64_t encode_data_blocks_micros = 0;
  uint64_t encode_index_blocks_micros = 0;
  uint64_t encode_snapshot_micros = 0;
  uint64_t output_micros = 0;
  uint64_t bytes_uploaded = 0;
  uint64_t bytes_written = 0;
  uint64_t num_kv = 0;
  uint64_t num_chunks = 0;
  uint64_t staging_bytes = 0;
  uint64_t device_capacity_bytes = 0;
  uint64_t grow_count = 0;
  uint64_t num_data_blocks = 0;
  uint64_t num_index_entries = 0;
};

struct GPUCompactionTimingSample {
  uint64_t total_micros = 0;
  uint64_t input_read_micros = 0;
  uint64_t upload_inputs_micros = 0;
  uint64_t decode_micros = 0;
  uint64_t sort_micros = 0;
  uint64_t dead_root_micros = 0;
  uint64_t unique_micros = 0;
  uint64_t layout_micros = 0;
  uint64_t encode_micros = 0;
  uint64_t encode_setup_micros = 0;
  uint64_t encode_data_blocks_micros = 0;
  uint64_t encode_index_blocks_micros = 0;
  uint64_t output_micros = 0;
  uint64_t install_micros = 0;
  uint64_t bytes_read = 0;
  uint64_t bytes_uploaded = 0;
  uint64_t bytes_written = 0;
  uint64_t num_inputs = 0;
  uint64_t num_outputs = 0;
  uint64_t total_num_kv = 0;
  uint64_t kept_num_kv = 0;
};

enum BackgroundActivityMask : uint32_t {
  kBackgroundActivityFlush = 1u << 0,
  kBackgroundActivityCompaction = 1u << 1,
  kBackgroundActivityGPUCompaction = 1u << 2,
  kBackgroundActivityGC = 1u << 3,
};

struct GCTimingSample {
  uint64_t total_micros = 0;
  uint64_t pick_victim_micros = 0;
  uint64_t rewrite_live_micros = 0;
  uint64_t read_segment_micros = 0;
  uint64_t pack_prepare_micros = 0;
  uint64_t host_alloc_micros = 0;
  uint64_t device_alloc_micros = 0;
  uint64_t gpu_h2d_micros = 0;
  uint64_t gpu_select_micros = 0;
  uint64_t gpu_scan_micros = 0;
  uint64_t gpu_pack_micros = 0;
  uint64_t gpu_d2h_micros = 0;
  uint64_t gpu_finalize_micros = 0;
  uint64_t cpu_pack_micros = 0;
  uint64_t append_micros = 0;
  uint64_t file_write_micros = 0;
  uint64_t meta_rebuild_micros = 0;
  uint64_t footer_micros = 0;
  uint64_t sync_close_micros = 0;
  uint64_t install_micros = 0;
  uint64_t root_recheck_micros = 0;
  uint64_t delete_old_micros = 0;
  uint64_t bytes_read = 0;
  uint64_t bytes_written = 0;
  uint64_t victim_payload_bytes = 0;
  uint64_t packed_payload_bytes = 0;
  uint64_t file_write_bytes = 0;
  uint64_t total_slots = 0;
  uint64_t live_slots = 0;
  uint64_t moved_live_values = 0;
  uint64_t stale_live_values = 0;
  uint64_t gpu_pack_count = 0;
  uint64_t gpu_fallback_count = 0;
  uint64_t prefetch_wait_micros = 0;
  uint64_t prefetch_hit_count = 0;
  uint64_t prefetch_bytes = 0;
  uint64_t prefetch_skip_busy_count = 0;
  uint64_t prefetch_nowait_busy_count = 0;
  uint64_t active_wall_micros = 0;
  uint64_t overlap_flush_micros = 0;
  uint64_t overlap_compaction_micros = 0;
  uint64_t overlap_gpu_compaction_micros = 0;
};

void ResetCoreTimingStats();
void RecordL0FlushTiming(uint64_t total_micros, uint64_t sync_micros,
                         uint64_t verify_micros, uint64_t bytes_written);
void RecordGPUFlushTiming(const GPUFlushTimingSample& sample);
void RecordGPUFlushOutputServiceTiming(uint64_t write_micros,
                                       uint64_t sync_micros,
                                       uint64_t verify_micros);
void RecordGPUFlushFallback();
void RecordGPUCompactionTiming(const GPUCompactionTimingSample& sample);
void RecordGPUCompactionOutputServiceTiming(uint64_t write_micros,
                                            uint64_t sync_micros,
                                            uint64_t verify_micros);
void RecordGCTiming(const GCTimingSample& sample);
void NoteBackgroundActivity(uint32_t mask, bool active);
uint32_t GetBackgroundActivityMask();
std::string FormatCoreTimingStats();

}  // namespace leveldb
