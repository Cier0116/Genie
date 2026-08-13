#include "db/core_timing_stats.h"

#include <algorithm>
#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <string>

namespace leveldb {
namespace {

struct CoreTimingStatsData {
  std::atomic<uint64_t> l0_flush_count{0};
  std::atomic<uint64_t> l0_flush_total_micros{0};
  std::atomic<uint64_t> l0_flush_sync_micros{0};
  std::atomic<uint64_t> l0_flush_verify_micros{0};
  std::atomic<uint64_t> l0_flush_bytes_written{0};

  std::atomic<uint64_t> gpu_flush_count{0};
  std::atomic<uint64_t> gpu_flush_fallback_count{0};
  std::atomic<uint64_t> gpu_flush_total_micros{0};
  std::atomic<uint64_t> gpu_flush_marshal_micros{0};
  std::atomic<uint64_t> gpu_flush_grow_micros{0};
  std::atomic<uint64_t> gpu_flush_marshal_pack_micros{0};
  std::atomic<uint64_t> gpu_flush_upload_micros{0};
  std::atomic<uint64_t> gpu_flush_upload_wait_micros{0};
  std::atomic<uint64_t> gpu_flush_layout_micros{0};
  std::atomic<uint64_t> gpu_flush_encode_micros{0};
  std::atomic<uint64_t> gpu_flush_encode_wait_micros{0};
  std::atomic<uint64_t> gpu_flush_encode_setup_micros{0};
  std::atomic<uint64_t> gpu_flush_encode_plan_micros{0};
  std::atomic<uint64_t> gpu_flush_encode_plan_copy_micros{0};
  std::atomic<uint64_t> gpu_flush_encode_data_blocks_micros{0};
  std::atomic<uint64_t> gpu_flush_encode_index_blocks_micros{0};
  std::atomic<uint64_t> gpu_flush_encode_snapshot_micros{0};
  std::atomic<uint64_t> gpu_flush_output_micros{0};
  std::atomic<uint64_t> gpu_flush_bytes_uploaded{0};
  std::atomic<uint64_t> gpu_flush_bytes_written{0};
  std::atomic<uint64_t> gpu_flush_num_kv{0};
  std::atomic<uint64_t> gpu_flush_num_chunks{0};
  std::atomic<uint64_t> gpu_flush_staging_bytes{0};
  std::atomic<uint64_t> gpu_flush_device_capacity_bytes{0};
  std::atomic<uint64_t> gpu_flush_grow_count{0};
  std::atomic<uint64_t> gpu_flush_num_data_blocks{0};
  std::atomic<uint64_t> gpu_flush_num_index_entries{0};
  std::atomic<uint64_t> gpu_flush_output_service_write_micros{0};
  std::atomic<uint64_t> gpu_flush_output_service_sync_micros{0};
  std::atomic<uint64_t> gpu_flush_output_service_verify_micros{0};

  std::atomic<uint64_t> gpu_compaction_count{0};
  std::atomic<uint64_t> gpu_compaction_total_micros{0};
  std::atomic<uint64_t> gpu_compaction_input_read_micros{0};
  std::atomic<uint64_t> gpu_compaction_upload_inputs_micros{0};
  std::atomic<uint64_t> gpu_compaction_decode_micros{0};
  std::atomic<uint64_t> gpu_compaction_sort_micros{0};
  std::atomic<uint64_t> gpu_compaction_dead_root_micros{0};
  std::atomic<uint64_t> gpu_compaction_unique_micros{0};
  std::atomic<uint64_t> gpu_compaction_layout_micros{0};
  std::atomic<uint64_t> gpu_compaction_encode_micros{0};
  std::atomic<uint64_t> gpu_compaction_encode_setup_micros{0};
  std::atomic<uint64_t> gpu_compaction_encode_data_blocks_micros{0};
  std::atomic<uint64_t> gpu_compaction_encode_index_blocks_micros{0};
  std::atomic<uint64_t> gpu_compaction_output_micros{0};
  std::atomic<uint64_t> gpu_compaction_install_micros{0};
  std::atomic<uint64_t> gpu_compaction_bytes_read{0};
  std::atomic<uint64_t> gpu_compaction_bytes_uploaded{0};
  std::atomic<uint64_t> gpu_compaction_bytes_written{0};
  std::atomic<uint64_t> gpu_compaction_num_inputs{0};
  std::atomic<uint64_t> gpu_compaction_num_outputs{0};
  std::atomic<uint64_t> gpu_compaction_total_num_kv{0};
  std::atomic<uint64_t> gpu_compaction_kept_num_kv{0};

  std::atomic<uint64_t> gpu_output_service_write_micros{0};
  std::atomic<uint64_t> gpu_output_service_sync_micros{0};
  std::atomic<uint64_t> gpu_output_service_verify_micros{0};

  std::atomic<uint64_t> gc_count{0};
  std::atomic<uint64_t> gc_total_micros{0};
  std::atomic<uint64_t> gc_pick_victim_micros{0};
  std::atomic<uint64_t> gc_rewrite_live_micros{0};
  std::atomic<uint64_t> gc_read_segment_micros{0};
  std::atomic<uint64_t> gc_pack_prepare_micros{0};
  std::atomic<uint64_t> gc_host_alloc_micros{0};
  std::atomic<uint64_t> gc_device_alloc_micros{0};
  std::atomic<uint64_t> gc_gpu_h2d_micros{0};
  std::atomic<uint64_t> gc_gpu_select_micros{0};
  std::atomic<uint64_t> gc_gpu_scan_micros{0};
  std::atomic<uint64_t> gc_gpu_pack_micros{0};
  std::atomic<uint64_t> gc_gpu_d2h_micros{0};
  std::atomic<uint64_t> gc_gpu_finalize_micros{0};
  std::atomic<uint64_t> gc_cpu_pack_micros{0};
  std::atomic<uint64_t> gc_append_micros{0};
  std::atomic<uint64_t> gc_file_write_micros{0};
  std::atomic<uint64_t> gc_meta_rebuild_micros{0};
  std::atomic<uint64_t> gc_footer_micros{0};
  std::atomic<uint64_t> gc_sync_close_micros{0};
  std::atomic<uint64_t> gc_install_micros{0};
  std::atomic<uint64_t> gc_root_recheck_micros{0};
  std::atomic<uint64_t> gc_delete_old_micros{0};
  std::atomic<uint64_t> gc_bytes_read{0};
  std::atomic<uint64_t> gc_bytes_written{0};
  std::atomic<uint64_t> gc_victim_payload_bytes{0};
  std::atomic<uint64_t> gc_packed_payload_bytes{0};
  std::atomic<uint64_t> gc_file_write_bytes{0};
  std::atomic<uint64_t> gc_total_slots{0};
  std::atomic<uint64_t> gc_live_slots{0};
  std::atomic<uint64_t> gc_moved_live_values{0};
  std::atomic<uint64_t> gc_stale_live_values{0};
  std::atomic<uint64_t> gc_gpu_pack_count{0};
  std::atomic<uint64_t> gc_gpu_fallback_count{0};
  std::atomic<uint64_t> gc_prefetch_wait_micros{0};
  std::atomic<uint64_t> gc_prefetch_hit_count{0};
  std::atomic<uint64_t> gc_prefetch_bytes{0};
  std::atomic<uint64_t> gc_prefetch_skip_busy_count{0};
  std::atomic<uint64_t> gc_prefetch_nowait_busy_count{0};
  std::atomic<uint64_t> gc_active_wall_micros{0};
  std::atomic<uint64_t> gc_overlap_flush_micros{0};
  std::atomic<uint64_t> gc_overlap_compaction_micros{0};
  std::atomic<uint64_t> gc_overlap_gpu_compaction_micros{0};

  std::atomic<uint32_t> active_background_mask{0};
};

CoreTimingStatsData g_stats;

inline double MicrosToMillis(uint64_t micros) {
  return static_cast<double>(micros) / 1000.0;
}

inline double BytesToMiB(uint64_t bytes) {
  return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

inline double ThroughputMiBs(uint64_t bytes, uint64_t micros) {
  if (micros == 0) return 0.0;
  return BytesToMiB(bytes) / (static_cast<double>(micros) / 1000000.0);
}

inline double PercentOf(uint64_t part, uint64_t whole) {
  if (whole == 0) return 0.0;
  return (static_cast<double>(part) * 100.0) / static_cast<double>(whole);
}

inline void AppendLine(std::string* out, const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  char stack_buf[512];
  int n = std::vsnprintf(stack_buf, sizeof(stack_buf), fmt, ap);
  va_end(ap);
  if (n <= 0) return;
  if (static_cast<size_t>(n) < sizeof(stack_buf)) {
    out->append(stack_buf, static_cast<size_t>(n));
    return;
  }
  std::string dyn(static_cast<size_t>(n), '\0');
  va_start(ap, fmt);
  std::vsnprintf(&dyn[0], dyn.size() + 1, fmt, ap);
  va_end(ap);
  out->append(dyn);
}

}  // namespace

void ResetCoreTimingStats() {
  g_stats.l0_flush_count.store(0, std::memory_order_relaxed);
  g_stats.l0_flush_total_micros.store(0, std::memory_order_relaxed);
  g_stats.l0_flush_sync_micros.store(0, std::memory_order_relaxed);
  g_stats.l0_flush_verify_micros.store(0, std::memory_order_relaxed);
  g_stats.l0_flush_bytes_written.store(0, std::memory_order_relaxed);

  g_stats.gpu_flush_count.store(0, std::memory_order_relaxed);
  g_stats.gpu_flush_fallback_count.store(0, std::memory_order_relaxed);
  g_stats.gpu_flush_total_micros.store(0, std::memory_order_relaxed);
  g_stats.gpu_flush_marshal_micros.store(0, std::memory_order_relaxed);
  g_stats.gpu_flush_grow_micros.store(0, std::memory_order_relaxed);
  g_stats.gpu_flush_marshal_pack_micros.store(0, std::memory_order_relaxed);
  g_stats.gpu_flush_upload_micros.store(0, std::memory_order_relaxed);
  g_stats.gpu_flush_upload_wait_micros.store(0, std::memory_order_relaxed);
  g_stats.gpu_flush_layout_micros.store(0, std::memory_order_relaxed);
  g_stats.gpu_flush_encode_micros.store(0, std::memory_order_relaxed);
  g_stats.gpu_flush_encode_wait_micros.store(0, std::memory_order_relaxed);
  g_stats.gpu_flush_encode_setup_micros.store(0, std::memory_order_relaxed);
  g_stats.gpu_flush_encode_plan_micros.store(0, std::memory_order_relaxed);
  g_stats.gpu_flush_encode_plan_copy_micros.store(0, std::memory_order_relaxed);
  g_stats.gpu_flush_encode_data_blocks_micros.store(0, std::memory_order_relaxed);
  g_stats.gpu_flush_encode_index_blocks_micros.store(0, std::memory_order_relaxed);
  g_stats.gpu_flush_encode_snapshot_micros.store(0, std::memory_order_relaxed);
  g_stats.gpu_flush_output_micros.store(0, std::memory_order_relaxed);
  g_stats.gpu_flush_bytes_uploaded.store(0, std::memory_order_relaxed);
  g_stats.gpu_flush_bytes_written.store(0, std::memory_order_relaxed);
  g_stats.gpu_flush_num_kv.store(0, std::memory_order_relaxed);
  g_stats.gpu_flush_num_chunks.store(0, std::memory_order_relaxed);
  g_stats.gpu_flush_staging_bytes.store(0, std::memory_order_relaxed);
  g_stats.gpu_flush_device_capacity_bytes.store(0, std::memory_order_relaxed);
  g_stats.gpu_flush_grow_count.store(0, std::memory_order_relaxed);
  g_stats.gpu_flush_num_data_blocks.store(0, std::memory_order_relaxed);
  g_stats.gpu_flush_num_index_entries.store(0, std::memory_order_relaxed);
  g_stats.gpu_flush_output_service_write_micros.store(0, std::memory_order_relaxed);
  g_stats.gpu_flush_output_service_sync_micros.store(0, std::memory_order_relaxed);
  g_stats.gpu_flush_output_service_verify_micros.store(0, std::memory_order_relaxed);

  g_stats.gpu_compaction_count.store(0, std::memory_order_relaxed);
  g_stats.gpu_compaction_total_micros.store(0, std::memory_order_relaxed);
  g_stats.gpu_compaction_input_read_micros.store(0, std::memory_order_relaxed);
  g_stats.gpu_compaction_upload_inputs_micros.store(0, std::memory_order_relaxed);
  g_stats.gpu_compaction_decode_micros.store(0, std::memory_order_relaxed);
  g_stats.gpu_compaction_sort_micros.store(0, std::memory_order_relaxed);
  g_stats.gpu_compaction_dead_root_micros.store(0, std::memory_order_relaxed);
  g_stats.gpu_compaction_unique_micros.store(0, std::memory_order_relaxed);
  g_stats.gpu_compaction_layout_micros.store(0, std::memory_order_relaxed);
  g_stats.gpu_compaction_encode_micros.store(0, std::memory_order_relaxed);
  g_stats.gpu_compaction_encode_setup_micros.store(0, std::memory_order_relaxed);
  g_stats.gpu_compaction_encode_data_blocks_micros.store(0, std::memory_order_relaxed);
  g_stats.gpu_compaction_encode_index_blocks_micros.store(0, std::memory_order_relaxed);
  g_stats.gpu_compaction_output_micros.store(0, std::memory_order_relaxed);
  g_stats.gpu_compaction_install_micros.store(0, std::memory_order_relaxed);
  g_stats.gpu_compaction_bytes_read.store(0, std::memory_order_relaxed);
  g_stats.gpu_compaction_bytes_uploaded.store(0, std::memory_order_relaxed);
  g_stats.gpu_compaction_bytes_written.store(0, std::memory_order_relaxed);
  g_stats.gpu_compaction_num_inputs.store(0, std::memory_order_relaxed);
  g_stats.gpu_compaction_num_outputs.store(0, std::memory_order_relaxed);
  g_stats.gpu_compaction_total_num_kv.store(0, std::memory_order_relaxed);
  g_stats.gpu_compaction_kept_num_kv.store(0, std::memory_order_relaxed);
  g_stats.gpu_output_service_write_micros.store(0, std::memory_order_relaxed);
  g_stats.gpu_output_service_sync_micros.store(0, std::memory_order_relaxed);
  g_stats.gpu_output_service_verify_micros.store(0, std::memory_order_relaxed);

  g_stats.gc_count.store(0, std::memory_order_relaxed);
  g_stats.gc_total_micros.store(0, std::memory_order_relaxed);
  g_stats.gc_pick_victim_micros.store(0, std::memory_order_relaxed);
  g_stats.gc_rewrite_live_micros.store(0, std::memory_order_relaxed);
  g_stats.gc_read_segment_micros.store(0, std::memory_order_relaxed);
  g_stats.gc_pack_prepare_micros.store(0, std::memory_order_relaxed);
  g_stats.gc_host_alloc_micros.store(0, std::memory_order_relaxed);
  g_stats.gc_device_alloc_micros.store(0, std::memory_order_relaxed);
  g_stats.gc_gpu_h2d_micros.store(0, std::memory_order_relaxed);
  g_stats.gc_gpu_select_micros.store(0, std::memory_order_relaxed);
  g_stats.gc_gpu_scan_micros.store(0, std::memory_order_relaxed);
  g_stats.gc_gpu_pack_micros.store(0, std::memory_order_relaxed);
  g_stats.gc_gpu_d2h_micros.store(0, std::memory_order_relaxed);
  g_stats.gc_gpu_finalize_micros.store(0, std::memory_order_relaxed);
  g_stats.gc_cpu_pack_micros.store(0, std::memory_order_relaxed);
  g_stats.gc_append_micros.store(0, std::memory_order_relaxed);
  g_stats.gc_file_write_micros.store(0, std::memory_order_relaxed);
  g_stats.gc_meta_rebuild_micros.store(0, std::memory_order_relaxed);
  g_stats.gc_footer_micros.store(0, std::memory_order_relaxed);
  g_stats.gc_sync_close_micros.store(0, std::memory_order_relaxed);
  g_stats.gc_install_micros.store(0, std::memory_order_relaxed);
  g_stats.gc_root_recheck_micros.store(0, std::memory_order_relaxed);
  g_stats.gc_delete_old_micros.store(0, std::memory_order_relaxed);
  g_stats.gc_bytes_read.store(0, std::memory_order_relaxed);
  g_stats.gc_bytes_written.store(0, std::memory_order_relaxed);
  g_stats.gc_victim_payload_bytes.store(0, std::memory_order_relaxed);
  g_stats.gc_packed_payload_bytes.store(0, std::memory_order_relaxed);
  g_stats.gc_file_write_bytes.store(0, std::memory_order_relaxed);
  g_stats.gc_total_slots.store(0, std::memory_order_relaxed);
  g_stats.gc_live_slots.store(0, std::memory_order_relaxed);
  g_stats.gc_moved_live_values.store(0, std::memory_order_relaxed);
  g_stats.gc_stale_live_values.store(0, std::memory_order_relaxed);
  g_stats.gc_gpu_pack_count.store(0, std::memory_order_relaxed);
  g_stats.gc_gpu_fallback_count.store(0, std::memory_order_relaxed);
  g_stats.gc_prefetch_wait_micros.store(0, std::memory_order_relaxed);
  g_stats.gc_prefetch_hit_count.store(0, std::memory_order_relaxed);
  g_stats.gc_prefetch_bytes.store(0, std::memory_order_relaxed);
  g_stats.gc_prefetch_skip_busy_count.store(0, std::memory_order_relaxed);
  g_stats.gc_prefetch_nowait_busy_count.store(0, std::memory_order_relaxed);
  g_stats.gc_active_wall_micros.store(0, std::memory_order_relaxed);
  g_stats.gc_overlap_flush_micros.store(0, std::memory_order_relaxed);
  g_stats.gc_overlap_compaction_micros.store(0, std::memory_order_relaxed);
  g_stats.gc_overlap_gpu_compaction_micros.store(0, std::memory_order_relaxed);
  g_stats.active_background_mask.store(0, std::memory_order_relaxed);
}

void RecordL0FlushTiming(uint64_t total_micros, uint64_t sync_micros,
                         uint64_t verify_micros, uint64_t bytes_written) {
  g_stats.l0_flush_count.fetch_add(1, std::memory_order_relaxed);
  g_stats.l0_flush_total_micros.fetch_add(total_micros, std::memory_order_relaxed);
  g_stats.l0_flush_sync_micros.fetch_add(sync_micros, std::memory_order_relaxed);
  g_stats.l0_flush_verify_micros.fetch_add(verify_micros, std::memory_order_relaxed);
  g_stats.l0_flush_bytes_written.fetch_add(bytes_written, std::memory_order_relaxed);
}

void RecordGPUFlushTiming(const GPUFlushTimingSample& sample) {
  g_stats.gpu_flush_count.fetch_add(1, std::memory_order_relaxed);
  g_stats.gpu_flush_total_micros.fetch_add(sample.total_micros, std::memory_order_relaxed);
  g_stats.gpu_flush_marshal_micros.fetch_add(sample.marshal_micros, std::memory_order_relaxed);
  g_stats.gpu_flush_grow_micros.fetch_add(sample.grow_micros, std::memory_order_relaxed);
  g_stats.gpu_flush_marshal_pack_micros.fetch_add(sample.marshal_pack_micros, std::memory_order_relaxed);
  g_stats.gpu_flush_upload_micros.fetch_add(sample.upload_micros, std::memory_order_relaxed);
  g_stats.gpu_flush_upload_wait_micros.fetch_add(sample.upload_wait_micros, std::memory_order_relaxed);
  g_stats.gpu_flush_layout_micros.fetch_add(sample.layout_micros, std::memory_order_relaxed);
  g_stats.gpu_flush_encode_micros.fetch_add(sample.encode_micros, std::memory_order_relaxed);
  g_stats.gpu_flush_encode_wait_micros.fetch_add(sample.encode_wait_micros, std::memory_order_relaxed);
  g_stats.gpu_flush_encode_setup_micros.fetch_add(sample.encode_setup_micros, std::memory_order_relaxed);
  g_stats.gpu_flush_encode_plan_micros.fetch_add(sample.encode_plan_micros, std::memory_order_relaxed);
  g_stats.gpu_flush_encode_plan_copy_micros.fetch_add(sample.encode_plan_copy_micros, std::memory_order_relaxed);
  g_stats.gpu_flush_encode_data_blocks_micros.fetch_add(sample.encode_data_blocks_micros, std::memory_order_relaxed);
  g_stats.gpu_flush_encode_index_blocks_micros.fetch_add(sample.encode_index_blocks_micros, std::memory_order_relaxed);
  g_stats.gpu_flush_encode_snapshot_micros.fetch_add(sample.encode_snapshot_micros, std::memory_order_relaxed);
  g_stats.gpu_flush_output_micros.fetch_add(sample.output_micros, std::memory_order_relaxed);
  g_stats.gpu_flush_bytes_uploaded.fetch_add(sample.bytes_uploaded, std::memory_order_relaxed);
  g_stats.gpu_flush_bytes_written.fetch_add(sample.bytes_written, std::memory_order_relaxed);
  g_stats.gpu_flush_num_kv.fetch_add(sample.num_kv, std::memory_order_relaxed);
  g_stats.gpu_flush_num_chunks.fetch_add(sample.num_chunks, std::memory_order_relaxed);
  g_stats.gpu_flush_staging_bytes.fetch_add(sample.staging_bytes, std::memory_order_relaxed);
  g_stats.gpu_flush_device_capacity_bytes.fetch_add(sample.device_capacity_bytes, std::memory_order_relaxed);
  g_stats.gpu_flush_grow_count.fetch_add(sample.grow_count, std::memory_order_relaxed);
  g_stats.gpu_flush_num_data_blocks.fetch_add(sample.num_data_blocks, std::memory_order_relaxed);
  g_stats.gpu_flush_num_index_entries.fetch_add(sample.num_index_entries, std::memory_order_relaxed);
}

void RecordGPUFlushOutputServiceTiming(uint64_t write_micros,
                                       uint64_t sync_micros,
                                       uint64_t verify_micros) {
  g_stats.gpu_flush_output_service_write_micros.fetch_add(write_micros, std::memory_order_relaxed);
  g_stats.gpu_flush_output_service_sync_micros.fetch_add(sync_micros, std::memory_order_relaxed);
  g_stats.gpu_flush_output_service_verify_micros.fetch_add(verify_micros, std::memory_order_relaxed);
}

void RecordGPUFlushFallback() {
  g_stats.gpu_flush_fallback_count.fetch_add(1, std::memory_order_relaxed);
}

void RecordGPUCompactionTiming(const GPUCompactionTimingSample& sample) {
  g_stats.gpu_compaction_count.fetch_add(1, std::memory_order_relaxed);
  g_stats.gpu_compaction_total_micros.fetch_add(sample.total_micros, std::memory_order_relaxed);
  g_stats.gpu_compaction_input_read_micros.fetch_add(sample.input_read_micros, std::memory_order_relaxed);
  g_stats.gpu_compaction_upload_inputs_micros.fetch_add(sample.upload_inputs_micros, std::memory_order_relaxed);
  g_stats.gpu_compaction_decode_micros.fetch_add(sample.decode_micros, std::memory_order_relaxed);
  g_stats.gpu_compaction_sort_micros.fetch_add(sample.sort_micros, std::memory_order_relaxed);
  g_stats.gpu_compaction_dead_root_micros.fetch_add(sample.dead_root_micros, std::memory_order_relaxed);
  g_stats.gpu_compaction_unique_micros.fetch_add(sample.unique_micros, std::memory_order_relaxed);
  g_stats.gpu_compaction_layout_micros.fetch_add(sample.layout_micros, std::memory_order_relaxed);
  g_stats.gpu_compaction_encode_micros.fetch_add(sample.encode_micros, std::memory_order_relaxed);
  g_stats.gpu_compaction_encode_setup_micros.fetch_add(sample.encode_setup_micros, std::memory_order_relaxed);
  g_stats.gpu_compaction_encode_data_blocks_micros.fetch_add(sample.encode_data_blocks_micros, std::memory_order_relaxed);
  g_stats.gpu_compaction_encode_index_blocks_micros.fetch_add(sample.encode_index_blocks_micros, std::memory_order_relaxed);
  g_stats.gpu_compaction_output_micros.fetch_add(sample.output_micros, std::memory_order_relaxed);
  g_stats.gpu_compaction_install_micros.fetch_add(sample.install_micros, std::memory_order_relaxed);
  g_stats.gpu_compaction_bytes_read.fetch_add(sample.bytes_read, std::memory_order_relaxed);
  g_stats.gpu_compaction_bytes_uploaded.fetch_add(sample.bytes_uploaded, std::memory_order_relaxed);
  g_stats.gpu_compaction_bytes_written.fetch_add(sample.bytes_written, std::memory_order_relaxed);
  g_stats.gpu_compaction_num_inputs.fetch_add(sample.num_inputs, std::memory_order_relaxed);
  g_stats.gpu_compaction_num_outputs.fetch_add(sample.num_outputs, std::memory_order_relaxed);
  g_stats.gpu_compaction_total_num_kv.fetch_add(sample.total_num_kv, std::memory_order_relaxed);
  g_stats.gpu_compaction_kept_num_kv.fetch_add(sample.kept_num_kv, std::memory_order_relaxed);
}

void RecordGPUCompactionOutputServiceTiming(uint64_t write_micros,
                                            uint64_t sync_micros,
                                            uint64_t verify_micros) {
  g_stats.gpu_output_service_write_micros.fetch_add(write_micros, std::memory_order_relaxed);
  g_stats.gpu_output_service_sync_micros.fetch_add(sync_micros, std::memory_order_relaxed);
  g_stats.gpu_output_service_verify_micros.fetch_add(verify_micros, std::memory_order_relaxed);
}

void RecordGCTiming(const GCTimingSample& sample) {
  g_stats.gc_count.fetch_add(1, std::memory_order_relaxed);
  g_stats.gc_total_micros.fetch_add(sample.total_micros, std::memory_order_relaxed);
  g_stats.gc_pick_victim_micros.fetch_add(sample.pick_victim_micros, std::memory_order_relaxed);
  g_stats.gc_rewrite_live_micros.fetch_add(sample.rewrite_live_micros, std::memory_order_relaxed);
  g_stats.gc_read_segment_micros.fetch_add(sample.read_segment_micros, std::memory_order_relaxed);
  g_stats.gc_pack_prepare_micros.fetch_add(sample.pack_prepare_micros, std::memory_order_relaxed);
  g_stats.gc_host_alloc_micros.fetch_add(sample.host_alloc_micros, std::memory_order_relaxed);
  g_stats.gc_device_alloc_micros.fetch_add(sample.device_alloc_micros, std::memory_order_relaxed);
  g_stats.gc_gpu_h2d_micros.fetch_add(sample.gpu_h2d_micros, std::memory_order_relaxed);
  g_stats.gc_gpu_select_micros.fetch_add(sample.gpu_select_micros, std::memory_order_relaxed);
  g_stats.gc_gpu_scan_micros.fetch_add(sample.gpu_scan_micros, std::memory_order_relaxed);
  g_stats.gc_gpu_pack_micros.fetch_add(sample.gpu_pack_micros, std::memory_order_relaxed);
  g_stats.gc_gpu_d2h_micros.fetch_add(sample.gpu_d2h_micros, std::memory_order_relaxed);
  g_stats.gc_gpu_finalize_micros.fetch_add(sample.gpu_finalize_micros, std::memory_order_relaxed);
  g_stats.gc_cpu_pack_micros.fetch_add(sample.cpu_pack_micros, std::memory_order_relaxed);
  g_stats.gc_append_micros.fetch_add(sample.append_micros, std::memory_order_relaxed);
  g_stats.gc_file_write_micros.fetch_add(sample.file_write_micros, std::memory_order_relaxed);
  g_stats.gc_meta_rebuild_micros.fetch_add(sample.meta_rebuild_micros, std::memory_order_relaxed);
  g_stats.gc_footer_micros.fetch_add(sample.footer_micros, std::memory_order_relaxed);
  g_stats.gc_sync_close_micros.fetch_add(sample.sync_close_micros, std::memory_order_relaxed);
  g_stats.gc_install_micros.fetch_add(sample.install_micros, std::memory_order_relaxed);
  g_stats.gc_root_recheck_micros.fetch_add(sample.root_recheck_micros, std::memory_order_relaxed);
  g_stats.gc_delete_old_micros.fetch_add(sample.delete_old_micros, std::memory_order_relaxed);
  g_stats.gc_bytes_read.fetch_add(sample.bytes_read, std::memory_order_relaxed);
  g_stats.gc_bytes_written.fetch_add(sample.bytes_written, std::memory_order_relaxed);
  g_stats.gc_victim_payload_bytes.fetch_add(sample.victim_payload_bytes, std::memory_order_relaxed);
  g_stats.gc_packed_payload_bytes.fetch_add(sample.packed_payload_bytes, std::memory_order_relaxed);
  g_stats.gc_file_write_bytes.fetch_add(sample.file_write_bytes, std::memory_order_relaxed);
  g_stats.gc_total_slots.fetch_add(sample.total_slots, std::memory_order_relaxed);
  g_stats.gc_live_slots.fetch_add(sample.live_slots, std::memory_order_relaxed);
  g_stats.gc_moved_live_values.fetch_add(sample.moved_live_values, std::memory_order_relaxed);
  g_stats.gc_stale_live_values.fetch_add(sample.stale_live_values, std::memory_order_relaxed);
  g_stats.gc_gpu_pack_count.fetch_add(sample.gpu_pack_count, std::memory_order_relaxed);
  g_stats.gc_gpu_fallback_count.fetch_add(sample.gpu_fallback_count, std::memory_order_relaxed);
  g_stats.gc_prefetch_wait_micros.fetch_add(sample.prefetch_wait_micros, std::memory_order_relaxed);
  g_stats.gc_prefetch_hit_count.fetch_add(sample.prefetch_hit_count, std::memory_order_relaxed);
  g_stats.gc_prefetch_bytes.fetch_add(sample.prefetch_bytes, std::memory_order_relaxed);
  g_stats.gc_prefetch_skip_busy_count.fetch_add(sample.prefetch_skip_busy_count, std::memory_order_relaxed);
  g_stats.gc_prefetch_nowait_busy_count.fetch_add(sample.prefetch_nowait_busy_count, std::memory_order_relaxed);
  g_stats.gc_active_wall_micros.fetch_add(sample.active_wall_micros, std::memory_order_relaxed);
  g_stats.gc_overlap_flush_micros.fetch_add(sample.overlap_flush_micros, std::memory_order_relaxed);
  g_stats.gc_overlap_compaction_micros.fetch_add(sample.overlap_compaction_micros, std::memory_order_relaxed);
  g_stats.gc_overlap_gpu_compaction_micros.fetch_add(sample.overlap_gpu_compaction_micros, std::memory_order_relaxed);
}

void NoteBackgroundActivity(uint32_t mask, bool active) {
  if (mask == 0) return;
  if (active) {
    g_stats.active_background_mask.fetch_or(mask, std::memory_order_relaxed);
  } else {
    g_stats.active_background_mask.fetch_and(~mask, std::memory_order_relaxed);
  }
}

uint32_t GetBackgroundActivityMask() {
  return g_stats.active_background_mask.load(std::memory_order_relaxed);
}

std::string FormatCoreTimingStats() {
  const uint64_t l0_count = g_stats.l0_flush_count.load(std::memory_order_relaxed);
  const uint64_t l0_total = g_stats.l0_flush_total_micros.load(std::memory_order_relaxed);
  const uint64_t l0_sync = g_stats.l0_flush_sync_micros.load(std::memory_order_relaxed);
  const uint64_t l0_verify = g_stats.l0_flush_verify_micros.load(std::memory_order_relaxed);
  const uint64_t l0_bytes = g_stats.l0_flush_bytes_written.load(std::memory_order_relaxed);

  const uint64_t flush_gpu_count = g_stats.gpu_flush_count.load(std::memory_order_relaxed);
  const uint64_t flush_gpu_fallback = g_stats.gpu_flush_fallback_count.load(std::memory_order_relaxed);
  const uint64_t flush_gpu_total = g_stats.gpu_flush_total_micros.load(std::memory_order_relaxed);
  const uint64_t flush_gpu_marshal = g_stats.gpu_flush_marshal_micros.load(std::memory_order_relaxed);
  const uint64_t flush_gpu_grow = g_stats.gpu_flush_grow_micros.load(std::memory_order_relaxed);
  const uint64_t flush_gpu_marshal_pack = g_stats.gpu_flush_marshal_pack_micros.load(std::memory_order_relaxed);
  const uint64_t flush_gpu_upload = g_stats.gpu_flush_upload_micros.load(std::memory_order_relaxed);
  const uint64_t flush_gpu_upload_wait = g_stats.gpu_flush_upload_wait_micros.load(std::memory_order_relaxed);
  const uint64_t flush_gpu_layout = g_stats.gpu_flush_layout_micros.load(std::memory_order_relaxed);
  const uint64_t flush_gpu_encode = g_stats.gpu_flush_encode_micros.load(std::memory_order_relaxed);
  const uint64_t flush_gpu_encode_wait = g_stats.gpu_flush_encode_wait_micros.load(std::memory_order_relaxed);
  const uint64_t flush_gpu_encode_setup = g_stats.gpu_flush_encode_setup_micros.load(std::memory_order_relaxed);
  const uint64_t flush_gpu_encode_plan = g_stats.gpu_flush_encode_plan_micros.load(std::memory_order_relaxed);
  const uint64_t flush_gpu_encode_plan_copy = g_stats.gpu_flush_encode_plan_copy_micros.load(std::memory_order_relaxed);
  const uint64_t flush_gpu_encode_data = g_stats.gpu_flush_encode_data_blocks_micros.load(std::memory_order_relaxed);
  const uint64_t flush_gpu_encode_index = g_stats.gpu_flush_encode_index_blocks_micros.load(std::memory_order_relaxed);
  const uint64_t flush_gpu_encode_snapshot = g_stats.gpu_flush_encode_snapshot_micros.load(std::memory_order_relaxed);
  const uint64_t flush_gpu_output = g_stats.gpu_flush_output_micros.load(std::memory_order_relaxed);
  const uint64_t flush_gpu_bytes_uploaded = g_stats.gpu_flush_bytes_uploaded.load(std::memory_order_relaxed);
  const uint64_t flush_gpu_bytes_written = g_stats.gpu_flush_bytes_written.load(std::memory_order_relaxed);
  const uint64_t flush_gpu_num_kv = g_stats.gpu_flush_num_kv.load(std::memory_order_relaxed);
  const uint64_t flush_gpu_num_chunks = g_stats.gpu_flush_num_chunks.load(std::memory_order_relaxed);
  const uint64_t flush_gpu_staging_bytes = g_stats.gpu_flush_staging_bytes.load(std::memory_order_relaxed);
  const uint64_t flush_gpu_device_capacity_bytes = g_stats.gpu_flush_device_capacity_bytes.load(std::memory_order_relaxed);
  const uint64_t flush_gpu_grow_count = g_stats.gpu_flush_grow_count.load(std::memory_order_relaxed);
  const uint64_t flush_gpu_num_data_blocks = g_stats.gpu_flush_num_data_blocks.load(std::memory_order_relaxed);
  const uint64_t flush_gpu_num_index_entries = g_stats.gpu_flush_num_index_entries.load(std::memory_order_relaxed);
  const uint64_t flush_gpu_output_write = g_stats.gpu_flush_output_service_write_micros.load(std::memory_order_relaxed);
  const uint64_t flush_gpu_output_sync = g_stats.gpu_flush_output_service_sync_micros.load(std::memory_order_relaxed);
  const uint64_t flush_gpu_output_verify = g_stats.gpu_flush_output_service_verify_micros.load(std::memory_order_relaxed);

  const uint64_t comp_count = g_stats.gpu_compaction_count.load(std::memory_order_relaxed);
  const uint64_t comp_total = g_stats.gpu_compaction_total_micros.load(std::memory_order_relaxed);
  const uint64_t comp_read = g_stats.gpu_compaction_input_read_micros.load(std::memory_order_relaxed);
  const uint64_t comp_upload = g_stats.gpu_compaction_upload_inputs_micros.load(std::memory_order_relaxed);
  const uint64_t comp_decode = g_stats.gpu_compaction_decode_micros.load(std::memory_order_relaxed);
  const uint64_t comp_sort = g_stats.gpu_compaction_sort_micros.load(std::memory_order_relaxed);
  const uint64_t comp_dead = g_stats.gpu_compaction_dead_root_micros.load(std::memory_order_relaxed);
  const uint64_t comp_unique = g_stats.gpu_compaction_unique_micros.load(std::memory_order_relaxed);
  const uint64_t comp_layout = g_stats.gpu_compaction_layout_micros.load(std::memory_order_relaxed);
  const uint64_t comp_encode = g_stats.gpu_compaction_encode_micros.load(std::memory_order_relaxed);
  const uint64_t comp_encode_setup = g_stats.gpu_compaction_encode_setup_micros.load(std::memory_order_relaxed);
  const uint64_t comp_encode_data = g_stats.gpu_compaction_encode_data_blocks_micros.load(std::memory_order_relaxed);
  const uint64_t comp_encode_index = g_stats.gpu_compaction_encode_index_blocks_micros.load(std::memory_order_relaxed);
  const uint64_t comp_output = g_stats.gpu_compaction_output_micros.load(std::memory_order_relaxed);
  const uint64_t comp_install = g_stats.gpu_compaction_install_micros.load(std::memory_order_relaxed);
  const uint64_t comp_bytes_read = g_stats.gpu_compaction_bytes_read.load(std::memory_order_relaxed);
  const uint64_t comp_bytes_uploaded = g_stats.gpu_compaction_bytes_uploaded.load(std::memory_order_relaxed);
  const uint64_t comp_bytes_written = g_stats.gpu_compaction_bytes_written.load(std::memory_order_relaxed);
  const uint64_t comp_inputs = g_stats.gpu_compaction_num_inputs.load(std::memory_order_relaxed);
  const uint64_t comp_outputs = g_stats.gpu_compaction_num_outputs.load(std::memory_order_relaxed);
  const uint64_t comp_total_kv = g_stats.gpu_compaction_total_num_kv.load(std::memory_order_relaxed);
  const uint64_t comp_kept_kv = g_stats.gpu_compaction_kept_num_kv.load(std::memory_order_relaxed);
  const uint64_t comp_output_write = g_stats.gpu_output_service_write_micros.load(std::memory_order_relaxed);
  const uint64_t comp_output_sync = g_stats.gpu_output_service_sync_micros.load(std::memory_order_relaxed);
  const uint64_t comp_output_verify = g_stats.gpu_output_service_verify_micros.load(std::memory_order_relaxed);

  const uint64_t gc_count = g_stats.gc_count.load(std::memory_order_relaxed);
  const uint64_t gc_total = g_stats.gc_total_micros.load(std::memory_order_relaxed);
  const uint64_t gc_pick = g_stats.gc_pick_victim_micros.load(std::memory_order_relaxed);
  const uint64_t gc_rewrite = g_stats.gc_rewrite_live_micros.load(std::memory_order_relaxed);
  const uint64_t gc_read_segment = g_stats.gc_read_segment_micros.load(std::memory_order_relaxed);
  const uint64_t gc_pack_prepare = g_stats.gc_pack_prepare_micros.load(std::memory_order_relaxed);
  const uint64_t gc_host_alloc = g_stats.gc_host_alloc_micros.load(std::memory_order_relaxed);
  const uint64_t gc_device_alloc = g_stats.gc_device_alloc_micros.load(std::memory_order_relaxed);
  const uint64_t gc_gpu_h2d = g_stats.gc_gpu_h2d_micros.load(std::memory_order_relaxed);
  const uint64_t gc_gpu_select = g_stats.gc_gpu_select_micros.load(std::memory_order_relaxed);
  const uint64_t gc_gpu_scan = g_stats.gc_gpu_scan_micros.load(std::memory_order_relaxed);
  const uint64_t gc_gpu_pack = g_stats.gc_gpu_pack_micros.load(std::memory_order_relaxed);
  const uint64_t gc_gpu_d2h = g_stats.gc_gpu_d2h_micros.load(std::memory_order_relaxed);
  const uint64_t gc_gpu_finalize = g_stats.gc_gpu_finalize_micros.load(std::memory_order_relaxed);
  const uint64_t gc_cpu_pack = g_stats.gc_cpu_pack_micros.load(std::memory_order_relaxed);
  const uint64_t gc_append = g_stats.gc_append_micros.load(std::memory_order_relaxed);
  const uint64_t gc_file_write = g_stats.gc_file_write_micros.load(std::memory_order_relaxed);
  const uint64_t gc_meta_rebuild = g_stats.gc_meta_rebuild_micros.load(std::memory_order_relaxed);
  const uint64_t gc_footer = g_stats.gc_footer_micros.load(std::memory_order_relaxed);
  const uint64_t gc_sync = g_stats.gc_sync_close_micros.load(std::memory_order_relaxed);
  const uint64_t gc_install = g_stats.gc_install_micros.load(std::memory_order_relaxed);
  const uint64_t gc_root_recheck = g_stats.gc_root_recheck_micros.load(std::memory_order_relaxed);
  const uint64_t gc_delete = g_stats.gc_delete_old_micros.load(std::memory_order_relaxed);
  const uint64_t gc_bytes_read = g_stats.gc_bytes_read.load(std::memory_order_relaxed);
  const uint64_t gc_bytes_written = g_stats.gc_bytes_written.load(std::memory_order_relaxed);
  const uint64_t gc_victim_payload = g_stats.gc_victim_payload_bytes.load(std::memory_order_relaxed);
  const uint64_t gc_packed_payload = g_stats.gc_packed_payload_bytes.load(std::memory_order_relaxed);
  const uint64_t gc_file_write_bytes = g_stats.gc_file_write_bytes.load(std::memory_order_relaxed);
  const uint64_t gc_total_slots = g_stats.gc_total_slots.load(std::memory_order_relaxed);
  const uint64_t gc_live_slots = g_stats.gc_live_slots.load(std::memory_order_relaxed);
  const uint64_t gc_moved = g_stats.gc_moved_live_values.load(std::memory_order_relaxed);
  const uint64_t gc_stale = g_stats.gc_stale_live_values.load(std::memory_order_relaxed);
  const uint64_t gc_gpu_count = g_stats.gc_gpu_pack_count.load(std::memory_order_relaxed);
  const uint64_t gc_gpu_fallbacks = g_stats.gc_gpu_fallback_count.load(std::memory_order_relaxed);
  const uint64_t gc_prefetch_wait = g_stats.gc_prefetch_wait_micros.load(std::memory_order_relaxed);
  const uint64_t gc_prefetch_hits = g_stats.gc_prefetch_hit_count.load(std::memory_order_relaxed);
  const uint64_t gc_prefetch_bytes = g_stats.gc_prefetch_bytes.load(std::memory_order_relaxed);
  const uint64_t gc_prefetch_skip_busy = g_stats.gc_prefetch_skip_busy_count.load(std::memory_order_relaxed);
  const uint64_t gc_prefetch_nowait_busy = g_stats.gc_prefetch_nowait_busy_count.load(std::memory_order_relaxed);
  const uint64_t gc_active_wall = g_stats.gc_active_wall_micros.load(std::memory_order_relaxed);
  const uint64_t gc_overlap_flush = g_stats.gc_overlap_flush_micros.load(std::memory_order_relaxed);
  const uint64_t gc_overlap_compaction = g_stats.gc_overlap_compaction_micros.load(std::memory_order_relaxed);
  const uint64_t gc_overlap_gpu_compaction = g_stats.gc_overlap_gpu_compaction_micros.load(std::memory_order_relaxed);

  std::string out;
  AppendLine(&out, "Core operation timing summary\n");
  AppendLine(&out, "=============================\n");

  AppendLine(&out,
             "L0 flushes: count=%llu total=%.3f ms avg=%.3f ms sync_total=%.3f ms verify_total=%.3f ms bytes=%.2f MiB throughput=%.2f MiB/s write_bw=%.2f MiB/s\n",
             (unsigned long long)l0_count, MicrosToMillis(l0_total),
             l0_count ? MicrosToMillis(l0_total) / static_cast<double>(l0_count) : 0.0,
             MicrosToMillis(l0_sync), MicrosToMillis(l0_verify),
             BytesToMiB(l0_bytes), ThroughputMiBs(l0_bytes, l0_total),
             ThroughputMiBs(l0_bytes, l0_total));

  AppendLine(&out,
             "GPU flushes: count=%llu fallback=%llu total=%.3f ms avg=%.3f ms throughput(upload+write)=%.2f MiB/s\n",
             (unsigned long long)flush_gpu_count,
             (unsigned long long)flush_gpu_fallback,
             MicrosToMillis(flush_gpu_total),
             flush_gpu_count ? MicrosToMillis(flush_gpu_total) / static_cast<double>(flush_gpu_count) : 0.0,
             ThroughputMiBs(flush_gpu_bytes_uploaded + flush_gpu_bytes_written, flush_gpu_total));
  AppendLine(&out,
             "  bytes: upload=%.2f MiB write=%.2f MiB avg_kv=%.0f avg_chunks=%.2f avg_staging=%.2f MiB avg_device_cap=%.2f MiB avg_grow=%.2f avg_bytes_per_kv=%.2f\n",
             BytesToMiB(flush_gpu_bytes_uploaded), BytesToMiB(flush_gpu_bytes_written),
             flush_gpu_count ? static_cast<double>(flush_gpu_num_kv) / flush_gpu_count : 0.0,
             flush_gpu_count ? static_cast<double>(flush_gpu_num_chunks) / flush_gpu_count : 0.0,
             flush_gpu_count ? BytesToMiB(flush_gpu_staging_bytes) / flush_gpu_count : 0.0,
             flush_gpu_count ? BytesToMiB(flush_gpu_device_capacity_bytes) / flush_gpu_count : 0.0,
             flush_gpu_count ? static_cast<double>(flush_gpu_grow_count) / flush_gpu_count : 0.0,
             flush_gpu_num_kv ? static_cast<double>(flush_gpu_bytes_written) / static_cast<double>(flush_gpu_num_kv) : 0.0);
  AppendLine(&out,
             "  structure: avg_data_blocks=%.2f avg_index_entries=%.2f\n",
             flush_gpu_count ? static_cast<double>(flush_gpu_num_data_blocks) / flush_gpu_count : 0.0,
             flush_gpu_count ? static_cast<double>(flush_gpu_num_index_entries) / flush_gpu_count : 0.0);
  AppendLine(&out,
             "  wall breakdown total(ms): marshal=%.3f grow=%.3f upload=%.3f layout=%.3f encode=%.3f output=%.3f\n",
             MicrosToMillis(flush_gpu_marshal), MicrosToMillis(flush_gpu_grow), MicrosToMillis(flush_gpu_upload),
             MicrosToMillis(flush_gpu_layout), MicrosToMillis(flush_gpu_encode), MicrosToMillis(flush_gpu_output));
  AppendLine(&out,
             "  pipeline waits total(ms): marshal_pack=%.3f upload_wait=%.3f encode_wait=%.3f\n",
             MicrosToMillis(flush_gpu_marshal_pack), MicrosToMillis(flush_gpu_upload_wait), MicrosToMillis(flush_gpu_encode_wait));
  AppendLine(&out,
             "  encode breakdown total(ms): setup=%.3f plan=%.3f plan_copy=%.3f data_blocks=%.3f index_blocks=%.3f snapshot=%.3f\n",
             MicrosToMillis(flush_gpu_encode_setup), MicrosToMillis(flush_gpu_encode_plan), MicrosToMillis(flush_gpu_encode_plan_copy),
             MicrosToMillis(flush_gpu_encode_data), MicrosToMillis(flush_gpu_encode_index), MicrosToMillis(flush_gpu_encode_snapshot));
  AppendLine(&out,
             "  output file service sum(ms): write=%.3f sync=%.3f verify=%.3f\n",
             MicrosToMillis(flush_gpu_output_write), MicrosToMillis(flush_gpu_output_sync), MicrosToMillis(flush_gpu_output_verify));

  AppendLine(&out,
             "GPU compactions: count=%llu total=%.3f ms avg=%.3f ms throughput(read+write)=%.2f MiB/s\n",
             (unsigned long long)comp_count, MicrosToMillis(comp_total),
             comp_count ? MicrosToMillis(comp_total) / static_cast<double>(comp_count) : 0.0,
             ThroughputMiBs(comp_bytes_read + comp_bytes_written, comp_total));
  AppendLine(&out,
             "  bytes: read=%.2f MiB upload=%.2f MiB write=%.2f MiB avg_inputs=%.2f avg_outputs=%.2f avg_kv=%.0f -> %.0f\n",
             BytesToMiB(comp_bytes_read), BytesToMiB(comp_bytes_uploaded),
             BytesToMiB(comp_bytes_written),
             comp_count ? static_cast<double>(comp_inputs) / comp_count : 0.0,
             comp_count ? static_cast<double>(comp_outputs) / comp_count : 0.0,
             comp_count ? static_cast<double>(comp_total_kv) / comp_count : 0.0,
             comp_count ? static_cast<double>(comp_kept_kv) / comp_count : 0.0);
  AppendLine(&out,
             "  wall breakdown total(ms): read=%.3f upload=%.3f decode=%.3f sort=%.3f dead=%.3f unique=%.3f layout=%.3f encode=%.3f output=%.3f install=%.3f\n",
             MicrosToMillis(comp_read), MicrosToMillis(comp_upload),
             MicrosToMillis(comp_decode), MicrosToMillis(comp_sort),
             MicrosToMillis(comp_dead), MicrosToMillis(comp_unique),
             MicrosToMillis(comp_layout), MicrosToMillis(comp_encode),
             MicrosToMillis(comp_output), MicrosToMillis(comp_install));
  AppendLine(&out,
             "  encode breakdown total(ms): setup=%.3f data_blocks=%.3f index_blocks=%.3f\n",
             MicrosToMillis(comp_encode_setup), MicrosToMillis(comp_encode_data),
             MicrosToMillis(comp_encode_index));
  AppendLine(&out,
             "  output file service sum(ms): write=%.3f sync=%.3f verify=%.3f write_bw=%.2f MiB/s\n",
             MicrosToMillis(comp_output_write), MicrosToMillis(comp_output_sync),
             MicrosToMillis(comp_output_verify),
             ThroughputMiBs(comp_bytes_written, comp_output_write));

  AppendLine(&out,
             "Background GC: count=%llu total=%.3f ms avg=%.3f ms throughput(read+write)=%.2f MiB/s moved_live_values=%llu gpu_pack=%llu gpu_fallback=%llu\n",
             (unsigned long long)gc_count, MicrosToMillis(gc_total),
             gc_count ? MicrosToMillis(gc_total) / static_cast<double>(gc_count) : 0.0,
             ThroughputMiBs(gc_bytes_read + gc_bytes_written, gc_total),
             (unsigned long long)gc_moved,
             (unsigned long long)gc_gpu_count,
             (unsigned long long)gc_gpu_fallbacks);
  AppendLine(&out,
             "  bytes: read=%.2f MiB write=%.2f MiB victim_payload=%.2f MiB packed_payload=%.2f MiB\n",
             BytesToMiB(gc_bytes_read), BytesToMiB(gc_bytes_written),
             BytesToMiB(gc_victim_payload), BytesToMiB(gc_packed_payload));
  AppendLine(&out,
             "  io service: gc_file_write_ms=%.3f gc_file_write_bytes=%.2f MiB gc_read_bw=%.2f MiB/s gc_write_bw=%.2f MiB/s\n",
             MicrosToMillis(gc_file_write), BytesToMiB(gc_file_write_bytes),
             ThroughputMiBs(gc_victim_payload, gc_read_segment),
             ThroughputMiBs(gc_file_write_bytes, gc_file_write));
  AppendLine(&out,
             "  avg per gc: victim_payload=%.2f MiB packed_payload=%.2f MiB avg_slots=%.0f avg_live_slots=%.0f stale_skipped=%.2f\n",
             gc_count ? BytesToMiB(gc_victim_payload) / static_cast<double>(gc_count) : 0.0,
             gc_count ? BytesToMiB(gc_packed_payload) / static_cast<double>(gc_count) : 0.0,
             gc_count ? static_cast<double>(gc_total_slots) / static_cast<double>(gc_count) : 0.0,
             gc_count ? static_cast<double>(gc_live_slots) / static_cast<double>(gc_count) : 0.0,
             gc_count ? static_cast<double>(gc_stale) / static_cast<double>(gc_count) : 0.0);
  AppendLine(&out,
             "  wall breakdown total(ms): pick=%.3f rewrite=%.3f footer=%.3f sync_close=%.3f install=%.3f delete_old=%.3f\n",
             MicrosToMillis(gc_pick), MicrosToMillis(gc_rewrite),
             MicrosToMillis(gc_footer), MicrosToMillis(gc_sync),
             MicrosToMillis(gc_install), MicrosToMillis(gc_delete));
  AppendLine(&out,
             "  rewrite breakdown total(ms): read=%.3f prepare=%.3f host_alloc=%.3f device_alloc=%.3f h2d=%.3f select=%.3f scan=%.3f gpu_pack=%.3f d2h=%.3f finalize=%.3f cpu_pack=%.3f append=%.3f meta=%.3f root_recheck=%.3f\n",
             MicrosToMillis(gc_read_segment), MicrosToMillis(gc_pack_prepare),
             MicrosToMillis(gc_host_alloc), MicrosToMillis(gc_device_alloc),
             MicrosToMillis(gc_gpu_h2d), MicrosToMillis(gc_gpu_select),
             MicrosToMillis(gc_gpu_scan), MicrosToMillis(gc_gpu_pack),
             MicrosToMillis(gc_gpu_d2h), MicrosToMillis(gc_gpu_finalize), MicrosToMillis(gc_cpu_pack),
             MicrosToMillis(gc_append), MicrosToMillis(gc_meta_rebuild),
             MicrosToMillis(gc_root_recheck));
  AppendLine(&out,
             "  prefetch: hits=%llu misses=%llu bytes=%.2f MiB wait=%.3f ms avg_hit_bytes=%.2f MiB busy_skip=%llu no_wait_busy=%llu\n",
             (unsigned long long)gc_prefetch_hits,
             (unsigned long long)(gc_count > gc_prefetch_hits ? gc_count - gc_prefetch_hits : 0),
             BytesToMiB(gc_prefetch_bytes), MicrosToMillis(gc_prefetch_wait),
             gc_prefetch_hits ? BytesToMiB(gc_prefetch_bytes) / static_cast<double>(gc_prefetch_hits) : 0.0,
             (unsigned long long)gc_prefetch_skip_busy,
             (unsigned long long)gc_prefetch_nowait_busy);
  AppendLine(&out,
             "  overlap(ms): active=%.3f flush=%.3f compaction=%.3f gpu_compaction=%.3f\n",
             MicrosToMillis(gc_active_wall), MicrosToMillis(gc_overlap_flush),
             MicrosToMillis(gc_overlap_compaction),
             MicrosToMillis(gc_overlap_gpu_compaction));
  AppendLine(&out,
             "  overlap ratios: flush=%.2f%% compaction=%.2f%% gpu_compaction=%.2f%% of active GC wall\n",
             PercentOf(gc_overlap_flush, gc_active_wall),
             PercentOf(gc_overlap_compaction, gc_active_wall),
             PercentOf(gc_overlap_gpu_compaction, gc_active_wall));

  return out;
}

}  // namespace leveldb
