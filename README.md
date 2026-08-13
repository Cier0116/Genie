* # ALLYZ

  ALLYZ is a research key-value store built on top of **LevelDB** for large-value workloads. It combines write-time key-value separation, an indirect value-location mapping, GPU-accelerated compaction and value-log garbage collection (GC), and asynchronous file output.

  The main goal is to reduce repeated movement of large values in the LSM-tree and avoid rewriting existing SSTables when GC relocates values.

  > **Note:** ALLYZ is a research prototype rather than a production-ready replacement for LevelDB.

  ## Overview

  A conventional LSM-tree stores keys and values together in MemTables and SSTables. Large values are therefore repeatedly read, sorted, and rewritten during flush and compaction. ALLYZ separates large values before they enter the LSM-tree:

  - large values are appended to a value log;
  - the LSM-tree stores a compact `ValueRef` instead of the full value;
  - `ValueRef` contains a logical `root_id`, not a physical value-log address;
  - an in-memory `root_index_` maps each `root_id` to the value's current physical location;
  - when GC moves a value, only `root_index_` is updated, while existing SSTables remain unchanged.

  This data organization also lets compaction report obsolete `root_id`s to the value-log manager so that GC can reclaim values that are no longer referenced by the LSM-tree.

  ## Key Features

  ### Write-time key-value separation

  ALLYZ keeps two write paths. Small values can remain inline in the LSM-tree, while values that meet the separation condition are appended to the active value-log segment before a `ValueRef` is inserted into the MemTable.

  The current `ValueRef` format is:

  ```text
  ValueRef = [tag | root_id | value_len]
  ```

  and a value-log record is stored as:

  ```text
  value-log record = [root_id | key_len | value_len | key | value]
  ```

  ### Indirect value-location mapping

  `root_id` is a logical value identifier and does not encode a segment number or byte offset. The current physical location is maintained separately in `root_index_`, including information such as the segment, slot, record offset, value offset, key length, and value length.

  The read path is therefore:

  ```text
  Get(key)
     |
     v
  MemTable / SSTable
     |
     +-- inline value ----------------------> return
     |
     +-- ValueRef(root_id)
                |
                v
            root_index_
                |
                v
          value-log location
                |
                v
              value
  ```

  ### GPU-accelerated value-log GC

  GC operates on sealed value-log segments. A segment with enough invalid records is selected as a victim, and the GPU performs the bulk data-processing steps:

  1. select live records;
  2. compute record lengths;
  3. compute packed output offsets with a prefix sum;
  4. copy live records into a contiguous output payload.

  The CPU writes the new segment and rechecks each `root_id` before installing the new location. A relocated value keeps the same `root_id`; only its entry in `root_index_` changes.

  ### GPU Compaction

  Because separated values are represented by compact `ValueRef`s, GPU compaction works mainly on keys, sequence numbers, and references rather than full values. The GPU pipeline performs SSTable decoding, sorting, version selection, and encoding.

  When an old `ValueRef` is removed during compaction, its `root_id` is collected and the corresponding value-log record is marked invalid. GC can then reclaim the record without scanning SSTables during collection.

  ### Asynchronous file output

  Flush, compaction, and GC use independent execution paths for generated files. GPU-produced SSTable bytes can be copied back to pinned host buffers in chunks and written to assigned offsets of the same output SSTable. This overlaps device-to-host transfer with file output and avoids treating every chunk as a separate SSTable.

  GC writes new value-log segments through its own sequential output path.

  ### GPU Flush extension

  ALLYZ also includes an experimental GPU Flush path. It offloads regular SSTable data-block encoding from an Immutable MemTable to the GPU while the CPU handles the remaining file construction and installation work. This path is treated as an extension rather than the main source of the system's performance gains.

  ## High-Level Architecture

  ```text
                           +----------------------+
  Put / Get -------------->|      LSM-tree        |
                           |  key + value/ValueRef|
                           +----------+-----------+
                                      |
                           ValueRef(root_id)
                                      |
                                      v
                              +---------------+
                              |  root_index_  |
                              | root_id ->    |
                              | location      |
                              +-------+-------+
                                      |
                                      v
                              +---------------+
                              |   Value Log   |
                              |   Segments    |
                              +-------+-------+
                                      |
                   +------------------+------------------+
                   |                                     |
                   v                                     v
          GPU Compaction                         GPU-assisted GC
     decode / sort / select / encode       select / scan / pack / rewrite
                   |                                     |
                   +----------- invalid root_ids --------+
  ```

  ## Repository Layout

  ```text
  db/
    db_impl.cc              Core write/read, compaction, GC, and value-log management
    db_async.cc             Optimized asynchronous/read paths
    write_batch.cc          Write-time separation and ValueRef insertion
    log_reader.{h,cc}       Value-log reading
    cuda/
      gpu_decoder.cu        GPU SSTable decoding
      gpu_sort.cu           GPU sorting
      gpu_encoder.cu        GPU SSTable encoding
      gpu_gc.cu             GPU value-log GC kernels
      gpu_coding.cu         GPU coding utilities
  
  benchmarks/
    db_bench.cc             DB_Bench-based evaluation
  
  ycsbc/
    ...                     YCSB-C workload runner and LevelDB adapter
  ```

  ## Requirements

  The GPU-enabled build requires:

  - Linux;
  - a C++17 compiler;
  - CMake;
  - NVIDIA CUDA Toolkit;
  - an NVIDIA GPU supported by the configured CUDA architecture;
  - the LevelDB third-party dependencies included by this repository/submodules.

  The system used for the paper evaluation included Ubuntu 22.04, CUDA 12.3, and an NVIDIA Tesla P100 GPU.

  ### CUDA architecture

  The current `CMakeLists.txt` sets:

  ```cmake
  CMAKE_CUDA_ARCHITECTURES 60
  ```

  which targets the Tesla P100 (`sm_60`). Change this value when building for a different GPU architecture.

  ## Building

  Clone the repository together with its submodules:

  ```bash
  git clone --recurse-submodules <repository-url>
  cd <repository-directory>
  ```

  Build the GPU-enabled version:

  ```bash
  cmake -S . -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DLEVELDB_USE_CUDA=ON \
    -DLEVELDB_BUILD_BENCHMARKS=ON \
    -DLEVELDB_BUILD_YCSB=ON
  
  cmake --build build -j$(nproc)
  ```

  The main benchmark binaries are generated as:

  ```text
  build/db_bench
  build/bin/ycsbc
  ```

  ## DB_Bench Example

  A simple 1 KB random-write run:

  ```bash
  rm -rf /tmp/allyz-db
  
  ./build/db_bench \
    --db=/tmp/allyz-db \
    --benchmarks=fillrandom \
    --num=1000000 \
    --value_size=1024 \
    --threads=1 \
    --compression=0
  ```

  Random reads can be run on the existing database with:

  ```bash
  ./build/db_bench \
    --db=/tmp/allyz-db \
    --benchmarks=readrandom \
    --use_existing_db=1 \
    --num=1000000 \
    --reads=1000000 \
    --value_size=1024 \
    --threads=2 \
    --compression=0
  ```

  The two-thread read configuration matches the point-query setup used in the paper evaluation and provides basic overlap between independent value-log reads.

  ## YCSB-C Example

  ALLYZ includes a YCSB-C runner. Prepare a workload property file and an empty database directory, then run:

  ```bash
  mkdir -p /tmp/allyz-ycsb
  
  ./build/bin/ycsbc \
    -filename /tmp/allyz-ycsb \
    -db leveldb \
    -configpath 0 \
    -P /path/to/workload.spec
  ```

  The read-only YCSB path contains additional point-read optimizations used by the experimental implementation, including internal read concurrency and hot-value caching. Results from that path should therefore be interpreted as end-to-end read-path performance rather than the isolated cost of `root_index_` lookup.

  ## Current Scope and Limitations

  ALLYZ is an experimental system built for studying GPU-assisted key-value separation. Important implementation boundaries include:

  - the optimized GPU compaction path is designed around the record format used in the evaluation; the current implementation expects fixed 16 B user keys and 13 B `ValueRef`s, with uncompressed SSTables and no active snapshots or tombstones on that path;
  - compatibility cases outside the optimized GPU compaction path are handled by the CPU path;
  - restart recovery scans value-log segments to rebuild `root_index_` and restore the `ValueRef`-to-value location mapping, but it does not claim to reconstruct all historical live/dead state that existed before restart;
  - the CUDA build configuration currently targets `sm_60` by default;
  - this repository should be treated as a research prototype, not as a production database.

  ## LevelDB Base

  ALLYZ is implemented by modifying Google LevelDB and keeps the original LevelDB public API and much of its storage infrastructure. The original LevelDB project was created by Sanjay Ghemawat and Jeff Dean.

  For background on the upstream project, see the original LevelDB documentation under `doc/` and the LevelDB source repository.

  ## License

  This repository retains the LevelDB license. See [`LICENSE`](https://chatgpt.com/c/LICENSE) for details.
