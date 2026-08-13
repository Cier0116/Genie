#pragma once

#include <cstddef>
#include <cstdint>

constexpr uint32_t kGPUBlockRestartInterval = 16;
constexpr size_t kGPUUserKeySize = 16;
constexpr size_t kGPUInternalKeySize = kGPUUserKeySize + 8;
constexpr size_t kGPUValueRefSize = 1 + 8 + 4;

// Compatibility aliases for the imported gParaKV-style GPU encoder.
constexpr uint32_t BlockRestartInterval = kGPUBlockRestartInterval;
constexpr size_t keySize_ = kGPUUserKeySize;
constexpr size_t valueSize_ = kGPUValueRefSize;
constexpr size_t num_kv_data_block = 100;
constexpr size_t max_num_data_block = 480;
constexpr size_t encoded_value_size = 1;
constexpr size_t key_value_size = 2 + encoded_value_size + keySize_ + 8 + valueSize_;
constexpr size_t encoded_index_entry = 15;
constexpr size_t size_index_entry = keySize_ + 8 + encoded_index_entry + 3;
