#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "leveldb/slice.h"
#include "leveldb/status.h"

namespace leveldb {

struct GPUGCSegmentPackResult {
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

struct GPUGCSegmentPackTiming {
  uint64_t total_micros = 0;
  uint64_t host_prepare_micros = 0;
  uint64_t host_alloc_micros = 0;
  uint64_t device_alloc_micros = 0;
  uint64_t h2d_micros = 0;
  uint64_t select_live_micros = 0;
  uint64_t scan_micros = 0;
  uint64_t pack_kernel_micros = 0;
  uint64_t d2h_micros = 0;
  uint64_t host_finalize_micros = 0;
  uint64_t device_free_micros = 0;
  uint64_t payload_bytes = 0;
  uint64_t packed_bytes = 0;
  uint64_t num_slots = 0;
  uint64_t num_live = 0;
};

Status GPUCompactValueSegmentRecords(const char* payload_h, size_t payload_bytes,
                                     const uint64_t* offsets_h,
                                     const uint8_t* live_h, size_t num_slots,
                                     GPUGCSegmentPackResult* result,
                                     GPUGCSegmentPackTiming* timing = nullptr);

}  // namespace leveldb
