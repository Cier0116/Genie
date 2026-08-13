#include "db/cuda/gpu_gc.cuh"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

#include <cuda_runtime.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/scan.h>
#include <thrust/system/cuda/execution_policy.h>

namespace leveldb {
namespace {

using Clock = std::chrono::steady_clock;

inline uint64_t ElapsedMicros(const Clock::time_point& start,
                              const Clock::time_point& end) {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(end - start)
          .count());
}

Status CudaErrorStatus(const char* op, cudaError_t error) {
  return Status::IOError(op, cudaGetErrorString(error));
}

inline double BytesToMiB(size_t bytes) {
  return static_cast<double>(bytes) / (1024.0 * 1024.0);
}

void LogVRAM(const char* tag) {
  size_t free_bytes = 0;
  size_t total_bytes = 0;
  cudaError_t error = cudaMemGetInfo(&free_bytes, &total_bytes);
  if (error != cudaSuccess) {
    std::fprintf(stderr, "[VRAM][GC] %-24s cudaMemGetInfo failed: %s\n", tag,
                 cudaGetErrorString(error));
    return;
  }
  const double free_mib = BytesToMiB(free_bytes);
  const double total_mib = BytesToMiB(total_bytes);
  const double used_mib = total_mib - free_mib;
  std::fprintf(stderr,
               "[VRAM][GC] %-24s used=%.1f MiB free=%.1f MiB total=%.1f MiB\n",
               tag, used_mib, free_mib, total_mib);
}

struct IsLiveFlag {
  __host__ __device__ bool operator()(uint8_t flag) const { return flag != 0; }
};

struct GPUWorkspace {
  cudaStream_t stream = nullptr;
  bool stream_ready = false;
  int copy_grid_blocks = 256;

  char* payload_d = nullptr;
  size_t payload_capacity = 0;

  uint8_t* live_d = nullptr;
  size_t live_capacity = 0;

  uint64_t* all_offsets_d = nullptr;
  size_t all_offsets_capacity = 0;

  uint64_t* live_slots_d = nullptr;
  size_t live_slots_capacity = 0;

  uint64_t* record_sizes_d = nullptr;
  size_t record_sizes_capacity = 0;

  uint64_t* output_offsets_d = nullptr;
  size_t output_offsets_capacity = 0;

  char* packed_records_d = nullptr;
  size_t packed_records_capacity = 0;

  char* packed_records_h = nullptr;
  size_t packed_records_host_capacity = 0;

  uint64_t* source_slots_h = nullptr;
  size_t source_slots_host_capacity = 0;

  uint64_t* output_offsets_h = nullptr;
  size_t output_offsets_host_capacity = 0;

  uint64_t* tail_values_h = nullptr;  // [last_offset, last_size]
  size_t tail_values_host_capacity = 0;

  std::vector<uint64_t> all_offsets_h;

  ~GPUWorkspace() {
    if (tail_values_h != nullptr) cudaFreeHost(tail_values_h);
    if (output_offsets_h != nullptr) cudaFreeHost(output_offsets_h);
    if (source_slots_h != nullptr) cudaFreeHost(source_slots_h);
    if (packed_records_h != nullptr) cudaFreeHost(packed_records_h);
    if (packed_records_d != nullptr) cudaFree(packed_records_d);
    if (output_offsets_d != nullptr) cudaFree(output_offsets_d);
    if (record_sizes_d != nullptr) cudaFree(record_sizes_d);
    if (live_slots_d != nullptr) cudaFree(live_slots_d);
    if (all_offsets_d != nullptr) cudaFree(all_offsets_d);
    if (live_d != nullptr) cudaFree(live_d);
    if (payload_d != nullptr) cudaFree(payload_d);
    if (stream_ready) cudaStreamDestroy(stream);
  }
};

void LogGCWorkspaceState(const char* tag, const GPUWorkspace& work,
                         size_t payload_bytes, size_t num_slots,
                         size_t num_live) {
  std::fprintf(
      stderr,
      "[GPU GC] %-24s payload=%.1f MiB slots=%zu live=%zu | payload_cap=%.1f MiB packed_cap=%.1f MiB live_cap=%.1f MiB offsets_cap=%.1f MiB live_slots_cap=%.1f MiB record_sizes_cap=%.1f MiB output_offsets_cap=%.1f MiB\n",
      tag, BytesToMiB(payload_bytes), num_slots, num_live,
      BytesToMiB(work.payload_capacity), BytesToMiB(work.packed_records_capacity),
      BytesToMiB(work.live_capacity * sizeof(uint8_t)),
      BytesToMiB(work.all_offsets_capacity * sizeof(uint64_t)),
      BytesToMiB(work.live_slots_capacity * sizeof(uint64_t)),
      BytesToMiB(work.record_sizes_capacity * sizeof(uint64_t)),
      BytesToMiB(work.output_offsets_capacity * sizeof(uint64_t)));
}

thread_local GPUWorkspace g_workspace;

Status EnsureStreamReady(GPUWorkspace* workspace) {
  if (workspace->stream_ready) return Status::OK();
  cudaError_t error =
      cudaStreamCreateWithFlags(&workspace->stream, cudaStreamNonBlocking);
  if (error != cudaSuccess) {
    workspace->stream = nullptr;
    workspace->stream_ready = false;
    return CudaErrorStatus("cudaStreamCreateWithFlags", error);
  }

  int device = 0;
  error = cudaGetDevice(&device);
  if (error != cudaSuccess) {
    return CudaErrorStatus("cudaGetDevice", error);
  }
  cudaDeviceProp prop;
  error = cudaGetDeviceProperties(&prop, device);
  if (error != cudaSuccess) {
    return CudaErrorStatus("cudaGetDeviceProperties", error);
  }
  workspace->copy_grid_blocks = std::max(1, prop.multiProcessorCount * 8);
  workspace->stream_ready = true;
  return Status::OK();
}

template <typename T>
Status EnsureDeviceBuffer(T** ptr, size_t* capacity, size_t needed_count,
                          const char* label,
                          GPUGCSegmentPackTiming* timing) {
  if (*capacity >= needed_count) return Status::OK();

  const Clock::time_point start = Clock::now();
  if (*ptr != nullptr) {
    cudaError_t error = cudaFree(*ptr);
    if (error != cudaSuccess) {
      return CudaErrorStatus("cudaFree device workspace", error);
    }
  }
  cudaError_t error =
      cudaMalloc(reinterpret_cast<void**>(ptr), needed_count * sizeof(T));
  if (error != cudaSuccess) {
    *ptr = nullptr;
    *capacity = 0;
    return CudaErrorStatus(label, error);
  }
  *capacity = needed_count;
  if (timing != nullptr) {
    timing->device_alloc_micros += ElapsedMicros(start, Clock::now());
  }
  return Status::OK();
}

Status EnsureDeviceByteBuffer(char** ptr, size_t* capacity, size_t needed_bytes,
                              const char* label,
                              GPUGCSegmentPackTiming* timing) {
  if (*capacity >= needed_bytes) return Status::OK();

  const Clock::time_point start = Clock::now();
  if (*ptr != nullptr) {
    cudaError_t error = cudaFree(*ptr);
    if (error != cudaSuccess) {
      return CudaErrorStatus("cudaFree device byte workspace", error);
    }
  }
  cudaError_t error = cudaMalloc(reinterpret_cast<void**>(ptr), needed_bytes);
  if (error != cudaSuccess) {
    *ptr = nullptr;
    *capacity = 0;
    return CudaErrorStatus(label, error);
  }
  *capacity = needed_bytes;
  if (timing != nullptr) {
    timing->device_alloc_micros += ElapsedMicros(start, Clock::now());
  }
  return Status::OK();
}

template <typename T>
Status EnsurePinnedHostBuffer(T** ptr, size_t* capacity, size_t needed_count,
                              const char* label,
                              GPUGCSegmentPackTiming* timing) {
  if (*capacity >= needed_count) return Status::OK();

  const Clock::time_point start = Clock::now();
  if (*ptr != nullptr) {
    cudaError_t error = cudaFreeHost(*ptr);
    if (error != cudaSuccess) {
      return CudaErrorStatus("cudaFreeHost pinned workspace", error);
    }
  }
  cudaError_t error =
      cudaMallocHost(reinterpret_cast<void**>(ptr), needed_count * sizeof(T));
  if (error != cudaSuccess) {
    *ptr = nullptr;
    *capacity = 0;
    return CudaErrorStatus(label, error);
  }
  *capacity = needed_count;
  if (timing != nullptr) {
    timing->host_alloc_micros += ElapsedMicros(start, Clock::now());
  }
  return Status::OK();
}

__global__ void ComputeRecordSizesKernel(const uint64_t* all_offsets,
                                         const uint64_t* live_slots,
                                         uint64_t* record_sizes,
                                         size_t num_live) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < num_live; i +=
       static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x)) {
    const uint64_t slot = live_slots[i];
    record_sizes[i] = all_offsets[slot + 1] - all_offsets[slot];
  }
}

__global__ void PackLiveRecordsKernel(const char* payload,
                                      const uint64_t* all_offsets,
                                      const uint64_t* live_slots,
                                      const uint64_t* output_offsets,
                                      char* packed_records,
                                      size_t num_live) {
  for (size_t rec = static_cast<size_t>(blockIdx.x); rec < num_live;
       rec += static_cast<size_t>(gridDim.x)) {
    const uint64_t slot = live_slots[rec];
    const uint64_t src_begin = all_offsets[slot];
    const uint64_t src_end = all_offsets[slot + 1];
    const uint64_t dst_begin = output_offsets[rec];
    const uint64_t len = src_end - src_begin;
    for (uint64_t j = threadIdx.x; j < len; j += blockDim.x) {
      packed_records[dst_begin + j] = payload[src_begin + j];
    }
  }
}

}  // namespace

Status GPUCompactValueSegmentRecords(const char* payload_h, size_t payload_bytes,
                                     const uint64_t* offsets_h,
                                     const uint8_t* live_h, size_t num_slots,
                                     GPUGCSegmentPackResult* result,
                                     GPUGCSegmentPackTiming* timing) {
  if (timing != nullptr) {
    *timing = GPUGCSegmentPackTiming();
    timing->payload_bytes = payload_bytes;
    timing->num_slots = num_slots;
  }

  result->packed_records.clear();
  result->packed_records_view = nullptr;
  result->packed_records_view_size = 0;
  result->source_slots.clear();
  result->output_offsets.clear();

  if (num_slots == 0) return Status::OK();
  if (offsets_h == nullptr || live_h == nullptr || payload_h == nullptr) {
    return Status::InvalidArgument("null GC pack input");
  }

  const Clock::time_point total_start = Clock::now();
  const size_t num_live = static_cast<size_t>(
      std::count_if(live_h, live_h + num_slots,
                    [](uint8_t flag) { return flag != 0; }));
  if (timing != nullptr) {
    timing->num_live = num_live;
  }
  if (num_live == 0) return Status::OK();
  if (payload_bytes == 0) {
    return Status::Corruption("empty payload with live GC slots");
  }

  GPUWorkspace& work = g_workspace;
  Status status = EnsureStreamReady(&work);
  if (!status.ok()) return status;

  //LogGCWorkspaceState("enter", work, payload_bytes, num_slots, num_live);
  //LogVRAM("gc enter");

  {
    const Clock::time_point start = Clock::now();
    work.all_offsets_h.resize(num_slots + 1);
    for (size_t i = 0; i < num_slots; ++i) {
      work.all_offsets_h[i] = offsets_h[i];
    }
    work.all_offsets_h[num_slots] = payload_bytes;
    if (timing != nullptr) {
      timing->host_prepare_micros += ElapsedMicros(start, Clock::now());
    }
  }

  status = EnsureDeviceByteBuffer(&work.payload_d, &work.payload_capacity,
                                  std::max<size_t>(payload_bytes, 1),
                                  "cudaMalloc payload_d", timing);
  if (!status.ok()) return status;
  status = EnsureDeviceBuffer(&work.live_d, &work.live_capacity,
                              std::max<size_t>(num_slots, 1),
                              "cudaMalloc live_d", timing);
  if (!status.ok()) return status;
  status = EnsureDeviceBuffer(&work.all_offsets_d, &work.all_offsets_capacity,
                              num_slots + 1, "cudaMalloc all_offsets_d",
                              timing);
  if (!status.ok()) return status;
  status = EnsureDeviceBuffer(&work.live_slots_d, &work.live_slots_capacity,
                              std::max<size_t>(num_slots, 1),
                              "cudaMalloc live_slots_d", timing);
  if (!status.ok()) return status;
  status = EnsureDeviceBuffer(&work.record_sizes_d,
                              &work.record_sizes_capacity,
                              std::max<size_t>(num_live, 1),
                              "cudaMalloc record_sizes_d", timing);
  if (!status.ok()) return status;
  status = EnsureDeviceBuffer(&work.output_offsets_d,
                              &work.output_offsets_capacity,
                              std::max<size_t>(num_live, 1),
                              "cudaMalloc output_offsets_d", timing);
  if (!status.ok()) return status;
  status = EnsureDeviceByteBuffer(&work.packed_records_d,
                                  &work.packed_records_capacity,
                                  std::max<size_t>(payload_bytes, 1),
                                  "cudaMalloc packed_records_d", timing);
  if (!status.ok()) return status;
  status = EnsurePinnedHostBuffer(&work.packed_records_h,
                                  &work.packed_records_host_capacity,
                                  std::max<size_t>(payload_bytes, 1),
                                  "cudaMallocHost packed_records_h", timing);
  if (!status.ok()) return status;
  status = EnsurePinnedHostBuffer(&work.source_slots_h,
                                  &work.source_slots_host_capacity,
                                  std::max<size_t>(num_live, 1),
                                  "cudaMallocHost source_slots_h", timing);
  if (!status.ok()) return status;
  status = EnsurePinnedHostBuffer(&work.output_offsets_h,
                                  &work.output_offsets_host_capacity,
                                  std::max<size_t>(num_live, 1),
                                  "cudaMallocHost output_offsets_h", timing);
  if (!status.ok()) return status;
  status = EnsurePinnedHostBuffer(&work.tail_values_h,
                                  &work.tail_values_host_capacity, size_t{2},
                                  "cudaMallocHost tail_values_h", timing);
  if (!status.ok()) return status;

  //LogGCWorkspaceState("after workspace ensure", work, payload_bytes, num_slots, num_live);
  //LogVRAM("after gc workspace ensure");

  cudaError_t error = cudaSuccess;
  {
    const Clock::time_point start = Clock::now();
    error = cudaMemcpyAsync(work.payload_d, payload_h, payload_bytes,
                            cudaMemcpyHostToDevice, work.stream);
    if (error != cudaSuccess) {
      return CudaErrorStatus("cudaMemcpyAsync payload_d", error);
    }
    error = cudaMemcpyAsync(work.live_d, live_h, num_slots * sizeof(uint8_t),
                            cudaMemcpyHostToDevice, work.stream);
    if (error != cudaSuccess) {
      return CudaErrorStatus("cudaMemcpyAsync live_d", error);
    }
    error = cudaMemcpyAsync(work.all_offsets_d, work.all_offsets_h.data(),
                            (num_slots + 1) * sizeof(uint64_t),
                            cudaMemcpyHostToDevice, work.stream);
    if (error != cudaSuccess) {
      return CudaErrorStatus("cudaMemcpyAsync all_offsets_d", error);
    }
    error = cudaStreamSynchronize(work.stream);
    if (error != cudaSuccess) {
      return CudaErrorStatus("cudaStreamSynchronize after H2D", error);
    }
    if (timing != nullptr) {
      timing->h2d_micros += ElapsedMicros(start, Clock::now());
    }
  }

  thrust::device_ptr<uint8_t> live_ptr(work.live_d);
  thrust::device_ptr<uint64_t> live_slots_ptr(work.live_slots_d);
  thrust::device_ptr<uint64_t> record_sizes_ptr(work.record_sizes_d);
  thrust::device_ptr<uint64_t> output_offsets_ptr(work.output_offsets_d);
  auto exec = thrust::cuda::par.on(work.stream);

  {
    const Clock::time_point start = Clock::now();
    LogVRAM("before thrust copy_if");
    auto live_end = thrust::copy_if(exec,
                                    thrust::counting_iterator<uint64_t>(0),
                                    thrust::counting_iterator<uint64_t>(num_slots),
                                    live_ptr, live_slots_ptr, IsLiveFlag());
    error = cudaStreamSynchronize(work.stream);
    if (error != cudaSuccess) {
      return CudaErrorStatus("cudaStreamSynchronize after live select", error);
    }
    const size_t device_live = static_cast<size_t>(live_end - live_slots_ptr);
    if (device_live != num_live) {
      return Status::Corruption("GPU GC live slot count mismatch");
    }
    if (timing != nullptr) {
      timing->select_live_micros += ElapsedMicros(start, Clock::now());
    }
  }

  const int threads = 256;
  const int record_blocks = std::max(1, std::min<int>(
      work.copy_grid_blocks, static_cast<int>(std::max<size_t>(num_live, 1))));

  uint64_t total_bytes = 0;
  {
    const Clock::time_point start = Clock::now();
    LogVRAM("before thrust scan");
    ComputeRecordSizesKernel<<<record_blocks, threads, 0, work.stream>>>(
        work.all_offsets_d, work.live_slots_d, work.record_sizes_d, num_live);
    error = cudaGetLastError();
    if (error != cudaSuccess) {
      return CudaErrorStatus("ComputeRecordSizesKernel", error);
    }
    thrust::exclusive_scan(exec, record_sizes_ptr, record_sizes_ptr + num_live,
                           output_offsets_ptr, uint64_t{0});
    error = cudaMemcpyAsync(work.tail_values_h, work.output_offsets_d + (num_live - 1),
                            sizeof(uint64_t), cudaMemcpyDeviceToHost,
                            work.stream);
    if (error != cudaSuccess) {
      return CudaErrorStatus("cudaMemcpyAsync last GC output offset", error);
    }
    error = cudaMemcpyAsync(work.tail_values_h + 1,
                            work.record_sizes_d + (num_live - 1),
                            sizeof(uint64_t), cudaMemcpyDeviceToHost,
                            work.stream);
    if (error != cudaSuccess) {
      return CudaErrorStatus("cudaMemcpyAsync last GC record size", error);
    }
    error = cudaStreamSynchronize(work.stream);
    if (error != cudaSuccess) {
      return CudaErrorStatus("cudaStreamSynchronize after scan", error);
    }
    total_bytes = work.tail_values_h[0] + work.tail_values_h[1];
    if (timing != nullptr) {
      timing->scan_micros += ElapsedMicros(start, Clock::now());
      timing->packed_bytes = total_bytes;
    }
  }

  if (total_bytes == 0) {
    return Status::Corruption("GPU GC produced zero packed bytes");
  }

  {
    const Clock::time_point start = Clock::now();
    PackLiveRecordsKernel<<<record_blocks, threads, 0, work.stream>>>(
        work.payload_d, work.all_offsets_d, work.live_slots_d,
        work.output_offsets_d, work.packed_records_d, num_live);
    error = cudaGetLastError();
    if (error != cudaSuccess) {
      return CudaErrorStatus("PackLiveRecordsKernel", error);
    }
    error = cudaStreamSynchronize(work.stream);
    if (error != cudaSuccess) {
      return CudaErrorStatus("cudaStreamSynchronize after pack kernel", error);
    }
    if (timing != nullptr) {
      timing->pack_kernel_micros += ElapsedMicros(start, Clock::now());
    }
  }

  {
    const Clock::time_point start = Clock::now();
    error = cudaMemcpyAsync(work.packed_records_h, work.packed_records_d,
                            total_bytes, cudaMemcpyDeviceToHost, work.stream);
    if (error != cudaSuccess) {
      return CudaErrorStatus("cudaMemcpyAsync packed_records_h", error);
    }
    error = cudaMemcpyAsync(work.source_slots_h, work.live_slots_d,
                            num_live * sizeof(uint64_t),
                            cudaMemcpyDeviceToHost, work.stream);
    if (error != cudaSuccess) {
      return CudaErrorStatus("cudaMemcpyAsync source_slots_h", error);
    }
    error = cudaMemcpyAsync(work.output_offsets_h, work.output_offsets_d,
                            num_live * sizeof(uint64_t),
                            cudaMemcpyDeviceToHost, work.stream);
    if (error != cudaSuccess) {
      return CudaErrorStatus("cudaMemcpyAsync output_offsets_h", error);
    }
    error = cudaStreamSynchronize(work.stream);
    if (error != cudaSuccess) {
      return CudaErrorStatus("cudaStreamSynchronize after D2H", error);
    }
    if (timing != nullptr) {
      timing->d2h_micros += ElapsedMicros(start, Clock::now());
    }
  }

  const Clock::time_point finalize_start = Clock::now();
  result->packed_records.clear();
  result->packed_records_view = work.packed_records_h;
  result->packed_records_view_size = total_bytes;
  result->source_slots.resize(num_live);
  if (num_live > 0) {
    std::memcpy(result->source_slots.data(), work.source_slots_h,
                num_live * sizeof(uint64_t));
  }
  result->output_offsets.resize(num_live);
  if (num_live > 0) {
    std::memcpy(result->output_offsets.data(), work.output_offsets_h,
                num_live * sizeof(uint64_t));
  }

  if (timing != nullptr) {
    timing->host_finalize_micros += ElapsedMicros(finalize_start, Clock::now());
    timing->total_micros = ElapsedMicros(total_start, Clock::now());
  }
  return Status::OK();
}

}  // namespace leveldb
