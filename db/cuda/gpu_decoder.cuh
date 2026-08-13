#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "db/cuda/gpu_sort.cuh"
#include "db/cuda/gpu_struct.cuh"
#include "leveldb/status.h"

void MallocInputFiles(GPUInputFile** input_files_d, size_t num_file);
void AddInputFile(size_t level, const std::string& file, uint64_t file_number,
                  GPUInputFile* input_file_d);
void ReleaseInputFiles(GPUInputFile* input_files_d, size_t num_inputs);
void ReleaseSource(GPUInputFile* input_files_d, GPUKeyValue* key_value_d,
                   size_t num_inputs);

leveldb::Status DecodeSSTables(size_t num_file, GPUInputFile* input_files_d,
                      size_t& all_num_kv, GPUKeyValue** key_value_d);

