#include "db/db_impl.h"

#include <algorithm>
#include <cassert>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "db/dbformat.h"
#include "db/memtable.h"
#include "db/snapshot.h"
#include "db/version_set.h"
#include "leveldb/status.h"
#include "util/mutexlock.h"
#include "util/random.h"

namespace leveldb {

class DBImpl::AsyncReadHandle : public AsyncGetHandle {
 public:
  ~AsyncReadHandle() override = default;
};

class DBImpl::OneShotAsyncReadHandle : public AsyncReadHandle {
 public:
  void MarkDone() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      done_ = true;
      cv_.notify_all();
    }
    published_.store(true, std::memory_order_release);
  }

  bool IsReady() const override {
    return published_.load(std::memory_order_acquire);
  }

  void Wait() override {
    if (!published_.load(std::memory_order_acquire)) {
      std::unique_lock<std::mutex> lock(mutex_);
      cv_.wait(lock, [&] { return done_; });
      lock.unlock();
      while (!published_.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
    }
  }

  void Release() override { delete this; }

 private:
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  bool done_ = false;
  std::atomic<bool> published_{false};
};

class DBImpl::SessionAsyncReadHandle : public AsyncReadHandle {
 public:
  void Bind(AsyncReadSessionImpl* session, uint32_t slot) {
    session_ = session;
    slot_ = slot;
  }

  void PrepareForReuse() {
    ready_.store(false, std::memory_order_release);
  }

  void MarkDone() { ready_.store(true, std::memory_order_release); }

  bool IsReady() const override {
    return ready_.load(std::memory_order_acquire);
  }

  void Wait() override {
    while (!ready_.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
  }

  void Release() override;

  int SlotIndex() const override { return static_cast<int>(slot_); }

 private:
  AsyncReadSessionImpl* session_ = nullptr;
  uint32_t slot_ = 0;
  std::atomic<bool> ready_{false};
};

struct DBImpl::AsyncReadTask {
  enum class Kind { kOneShot, kSession };

  Kind kind = Kind::kOneShot;
  ReadOptions options;
  std::string owned_key;
  const char* key_data = nullptr;
  size_t key_size = 0;
  std::string* value = nullptr;
  Status* status = nullptr;
  AsyncReadHandle* handle = nullptr;
  AsyncReadSessionImpl* session = nullptr;
  uint32_t slot = 0;
};

class DBImpl::AsyncReadSessionImpl : public AsyncReadSession {
 public:
  AsyncReadSessionImpl(DBImpl* db, const ReadOptions& options, size_t depth)
      : db_(db), options_(options), slots_(std::max<size_t>(1, depth)) {
    free_slots_.reserve(slots_.size());
    for (size_t i = 0; i < slots_.size(); ++i) {
      Slot& slot = slots_[i];
      slot.handle.Bind(this, static_cast<uint32_t>(i));
      slot.task.kind = AsyncReadTask::Kind::kSession;
      slot.task.options = options_;
      slot.task.handle = &slot.handle;
      slot.task.session = this;
      slot.task.slot = static_cast<uint32_t>(i);
      free_slots_.push_back(static_cast<uint32_t>(slots_.size() - 1 - i));
    }
  }

  ~AsyncReadSessionImpl() override {
    {
      std::unique_lock<std::mutex> lock(active_mutex_);
      active_cv_.wait(lock, [&] { return active_tasks_ == 0; });
    }
    {
      std::lock_guard<std::mutex> lock(done_mutex_);
      shutdown_ = true;
    }
    done_cv_.notify_all();
  }

  AsyncReadTask* Submit(const Slice& key, std::string* value, Status* status) {
    assert(!free_slots_.empty());
    const uint32_t slot_index = free_slots_.back();
    free_slots_.pop_back();
    Slot& slot = slots_[slot_index];
    slot.handle.PrepareForReuse();
    slot.SetKey(key);
    slot.task.value = value;
    slot.task.status = status;
    {
      std::lock_guard<std::mutex> lock(active_mutex_);
      ++active_tasks_;
    }
    return &slot.task;
  }

  AsyncGetHandle* WaitAnyReady() {
    std::unique_lock<std::mutex> lock(done_mutex_);
    done_cv_.wait(lock, [&] { return shutdown_ || !done_slots_.empty(); });
    if (done_slots_.empty()) {
      return nullptr;
    }
    const uint32_t slot_index = done_slots_.front();
    done_slots_.pop_front();
    return &slots_[slot_index].handle;
  }

  void NotifyDone(uint32_t slot) {
    {
      std::lock_guard<std::mutex> lock(done_mutex_);
      done_slots_.push_back(slot);
    }
    done_cv_.notify_one();
  }

  void RecycleSlot(uint32_t slot) {
    Slot& s = slots_[slot];
    s.ResetAfterRetire();
    free_slots_.push_back(slot);
  }

  void OnTaskRetired() {
    bool notify = false;
    {
      std::lock_guard<std::mutex> lock(active_mutex_);
      assert(active_tasks_ > 0);
      --active_tasks_;
      notify = (active_tasks_ == 0);
    }
    if (notify) {
      active_cv_.notify_all();
    }
  }

 private:
  struct Slot {
    static constexpr size_t kInlineKeyBytes = 32;

    void SetKey(const Slice& key) {
      task.owned_key.clear();
      if (key.size() <= kInlineKeyBytes) {
        std::memcpy(inline_key, key.data(), key.size());
        task.key_data = inline_key;
      } else {
        heap_key.assign(key.data(), key.data() + key.size());
        task.key_data = heap_key.data();
      }
      task.key_size = key.size();
    }

    void ResetAfterRetire() {
      task.value = nullptr;
      task.status = nullptr;
      task.key_data = nullptr;
      task.key_size = 0;
      heap_key.clear();
    }

    AsyncReadTask task;
    SessionAsyncReadHandle handle;
    char inline_key[kInlineKeyBytes];
    std::vector<char> heap_key;
  };

  DBImpl* db_;
  ReadOptions options_;
  std::vector<Slot> slots_;
  std::vector<uint32_t> free_slots_;
  std::mutex done_mutex_;
  std::condition_variable done_cv_;
  std::deque<uint32_t> done_slots_;
  bool shutdown_ = false;

  std::mutex active_mutex_;
  std::condition_variable active_cv_;
  size_t active_tasks_ = 0;
};

void DBImpl::SessionAsyncReadHandle::Release() {
  if (session_ != nullptr) {
    session_->RecycleSlot(slot_);
  }
}

void DBImpl::StartAsyncReadWorkers() {
  async_read_shutdown_ = false;
  async_read_workers_.reserve(options_.internal_read_threads);
  for (int i = 0; i < options_.internal_read_threads; ++i) {
    async_read_workers_.emplace_back([this] { AsyncReadWorkerLoop(); });
  }
}

void DBImpl::StopAsyncReadWorkers() {
  {
    std::lock_guard<std::mutex> lock(async_read_mutex_);
    async_read_shutdown_ = true;
    ++async_done_epoch_;
  }
  async_read_cv_.notify_all();
  async_done_cv_.notify_all();
  for (std::thread& worker : async_read_workers_) {
    if (worker.joinable()) {
      worker.join();
    }
  }
  async_read_workers_.clear();

  std::deque<AsyncReadTask*> leftover;
  {
    std::lock_guard<std::mutex> lock(async_read_mutex_);
    leftover.swap(async_read_queue_);
  }
  while (!leftover.empty()) {
    AsyncReadTask* task = leftover.front();
    leftover.pop_front();
    if (task->status != nullptr) {
      *task->status = Status::IOError("async read pipeline stopped");
    }
    if (task->kind == AsyncReadTask::Kind::kSession) {
      static_cast<SessionAsyncReadHandle*>(task->handle)->MarkDone();
      task->session->NotifyDone(task->slot);
      task->session->OnTaskRetired();
    } else {
      static_cast<OneShotAsyncReadHandle*>(task->handle)->MarkDone();
      delete task;
    }
  }
  async_done_cv_.notify_all();
}

void DBImpl::AsyncReadWorkerLoop() {
  while (true) {
    AsyncReadTask* task = nullptr;
    {
      std::unique_lock<std::mutex> lock(async_read_mutex_);
      async_read_cv_.wait(lock, [&] {
        return async_read_shutdown_ || !async_read_queue_.empty();
      });
      if (async_read_shutdown_ && async_read_queue_.empty()) {
        return;
      }
      task = async_read_queue_.front();
      async_read_queue_.pop_front();
    }

    Status status =
        Get(task->options, Slice(task->key_data, task->key_size), task->value);
    if (task->status != nullptr) {
      *task->status = status;
    }

    if (task->kind == AsyncReadTask::Kind::kSession) {
      static_cast<SessionAsyncReadHandle*>(task->handle)->MarkDone();
      task->session->NotifyDone(task->slot);
      task->session->OnTaskRetired();
    } else {
      static_cast<OneShotAsyncReadHandle*>(task->handle)->MarkDone();
      {
        std::lock_guard<std::mutex> lock(async_read_mutex_);
        ++async_done_epoch_;
      }
      async_done_cv_.notify_one();
      delete task;
    }
  }
}

Status DBImpl::Get(const ReadOptions& options, const Slice& key,
                   std::string* value) {
  Status s;
  MutexLock l(&mutex_);
  SequenceNumber snapshot;
  if (options.snapshot != nullptr) {
    snapshot =
        static_cast<const SnapshotImpl*>(options.snapshot)->sequence_number();
  } else {
    snapshot = versions_->LastSequence();
  }

  MemTable* mem = mem_;
  MemTable* imm = imm_;
  Version* current = versions_->current();
  mem->Ref();
  if (imm != nullptr) imm->Ref();
  current->Ref();

  bool have_stat_update = false;
  Version::GetStats stats;

  {
    mutex_.Unlock();
    LookupKey lkey(key, snapshot);
    if (mem->Get(lkey, value, &s)) {
    } else if (imm != nullptr && imm->Get(lkey, value, &s)) {
    } else {
      s = current->Get(options, lkey, value, &stats);
      have_stat_update = true;
    }

    if (s.ok()) {
      s = ResolveValueRefForRead(key, Slice(*value), value);
    }

    mutex_.Lock();
  }

  if (have_stat_update && current->UpdateStats(stats)) {
    MaybeScheduleCompaction();
  }
  mem->Unref();
  if (imm != nullptr) imm->Unref();
  current->Unref();
  return s;
}

AsyncGetHandle* DBImpl::GetAsync(const ReadOptions& options, const Slice& key,
                                 std::string* value, Status* status) {
  AsyncReadTask* task = new AsyncReadTask;
  task->kind = AsyncReadTask::Kind::kOneShot;
  task->options = options;
  task->owned_key = key.ToString();
  task->key_data = task->owned_key.data();
  task->key_size = task->owned_key.size();
  task->value = value;
  task->status = status;
  task->handle = new OneShotAsyncReadHandle;
  {
    std::lock_guard<std::mutex> lock(async_read_mutex_);
    async_read_queue_.push_back(task);
  }
  async_read_cv_.notify_one();
  return task->handle;
}

void DBImpl::WaitAsync(AsyncGetHandle* handle) {
  if (handle == nullptr) return;
  handle->Wait();
  handle->Release();
}

AsyncGetHandle* DBImpl::WaitAnyAsync(AsyncGetHandle* const* handles,
                                     size_t n) {
  if (n == 0) return nullptr;

  auto find_ready = [&]() -> AsyncGetHandle* {
    for (size_t i = 0; i < n; ++i) {
      if (handles[i] != nullptr && handles[i]->IsReady()) {
        return handles[i];
      }
    }
    return nullptr;
  };

  if (AsyncGetHandle* ready = find_ready()) {
    return ready;
  }

  std::unique_lock<std::mutex> lock(async_read_mutex_);
  while (true) {
    if (AsyncGetHandle* ready = find_ready()) {
      return ready;
    }

    const uint64_t observed_epoch = async_done_epoch_;
    async_done_cv_.wait(lock, [&] {
      return async_read_shutdown_ || async_done_epoch_ != observed_epoch;
    });

    if (async_read_shutdown_) {
      if (AsyncGetHandle* ready = find_ready()) {
        return ready;
      }
      return nullptr;
    }
  }
}

size_t DBImpl::GetAsyncConcurrency() const {
  return static_cast<size_t>(options_.internal_read_threads);
}

AsyncReadSession* DBImpl::StartAsyncReadSession(const ReadOptions& options,
                                                size_t depth_hint) {
  const size_t depth = std::max<size_t>(1, depth_hint);
  return new AsyncReadSessionImpl(this, options, depth);
}

void DBImpl::FinishAsyncReadSession(AsyncReadSession* session) {
  delete static_cast<AsyncReadSessionImpl*>(session);
}

AsyncGetHandle* DBImpl::GetAsync(AsyncReadSession* session, const Slice& key,
                                 std::string* value, Status* status) {
  if (session == nullptr) {
    ReadOptions options;
    return GetAsync(options, key, value, status);
  }
  AsyncReadSessionImpl* read_session =
      static_cast<AsyncReadSessionImpl*>(session);
  AsyncReadTask* task = read_session->Submit(key, value, status);
  {
    std::lock_guard<std::mutex> lock(async_read_mutex_);
    async_read_queue_.push_back(task);
  }
  async_read_cv_.notify_one();
  return task->handle;
}

AsyncGetHandle* DBImpl::WaitAnyAsync(AsyncReadSession* session) {
  if (session == nullptr) return nullptr;
  return static_cast<AsyncReadSessionImpl*>(session)->WaitAnyReady();
}

bool DBImpl::RunInternalReadRandom(const ReadOptions& options,
                                   int64_t num_reads, int key_range,
                                   uint32_t thread_seed, size_t key_prefix,
                                   InternalReadRandomStats* stats) {
  if (num_reads <= 0 || key_range <= 0 || options_.internal_read_threads <= 1 ||
      stats == nullptr) {
    return false;
  }

  struct LocalStats {
    uint64_t found = 0;
    uint64_t bytes = 0;
  };

  const int worker_count = std::max(1, options_.internal_read_threads);
  std::vector<std::thread> workers;
  std::vector<LocalStats> locals(static_cast<size_t>(worker_count));
  workers.reserve(static_cast<size_t>(worker_count));

  for (int tid = 0; tid < worker_count; ++tid) {
    workers.emplace_back([&, tid] {
      char key_buf[1024];
      assert(key_prefix + 16 < sizeof(key_buf));
      std::memset(key_buf, 'a', key_prefix);
      std::string value;
      LocalStats local;
      Random rnd(thread_seed);
      const int64_t reads_for_thread =
          num_reads / worker_count + (tid < (num_reads % worker_count) ? 1 : 0);

      for (int64_t i = 0; i < reads_for_thread; ++i) {
        const int k = rnd.Uniform(key_range);
        std::snprintf(key_buf + key_prefix, sizeof(key_buf) - key_prefix,
                      "%016d", k);
        const Slice key(key_buf, key_prefix + 16);
        Status s = Get(options, key, &value);
        if (s.ok()) {
          ++local.found;
          local.bytes += static_cast<uint64_t>(16 + value.size());
        }
      }

      locals[static_cast<size_t>(tid)] = local;
    });
  }

  for (std::thread& worker : workers) {
    worker.join();
  }

  stats->found = 0;
  stats->bytes = 0;
  for (const LocalStats& local : locals) {
    stats->found += local.found;
    stats->bytes += local.bytes;
  }
  return true;
}


AsyncGetHandle::~AsyncGetHandle() = default;

bool AsyncGetHandle::IsReady() const { return true; }

void AsyncGetHandle::Wait() {}

void AsyncGetHandle::Release() { delete this; }

int AsyncGetHandle::SlotIndex() const { return -1; }

AsyncReadSession::~AsyncReadSession() = default;

namespace {
class CompletedAsyncGetHandle : public AsyncGetHandle {};
}  // namespace

AsyncGetHandle* DB::GetAsync(const ReadOptions& options, const Slice& key,
                             std::string* value, Status* status) {
  Status s = Get(options, key, value);
  if (status != nullptr) *status = s;
  return new CompletedAsyncGetHandle;
}

void DB::WaitAsync(AsyncGetHandle* handle) {
  if (handle == nullptr) return;
  handle->Wait();
  handle->Release();
}

AsyncGetHandle* DB::WaitAnyAsync(AsyncGetHandle* const* handles, size_t n) {
  if (n == 0) return nullptr;
  while (true) {
    for (size_t i = 0; i < n; ++i) {
      if (handles[i] != nullptr && handles[i]->IsReady()) {
        return handles[i];
      }
    }
    std::this_thread::yield();
  }
}

size_t DB::GetAsyncConcurrency() const { return 1; }

AsyncReadSession* DB::StartAsyncReadSession(const ReadOptions& /*options*/,
                                            size_t /*depth_hint*/) {
  return nullptr;
}

void DB::FinishAsyncReadSession(AsyncReadSession* session) { delete session; }

AsyncGetHandle* DB::GetAsync(AsyncReadSession* /*session*/, const Slice& key,
                             std::string* value, Status* status) {
  ReadOptions options;
  return GetAsync(options, key, value, status);
}

AsyncGetHandle* DB::WaitAnyAsync(AsyncReadSession* /*session*/) {
  return nullptr;
}

bool DB::RunInternalReadRandom(const ReadOptions& /*options*/,
                               int64_t /*num_reads*/, int /*key_range*/,
                               uint32_t /*thread_seed*/,
                               size_t /*key_prefix*/,
                               InternalReadRandomStats* /*stats*/) {
  return false;
}

}  // namespace leveldb
