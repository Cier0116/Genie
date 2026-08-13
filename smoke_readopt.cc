#include "leveldb/db.h"
#include <cassert>
#include <iostream>
#include <string>
int main() {
  std::string dbname = "/tmp/leveldb_readopt_smoke_db";
  leveldb::Options options;
  options.create_if_missing = true;
  options.error_if_exists = false;
  leveldb::DB* db = nullptr;
  auto s = leveldb::DB::Open(options, dbname, &db);
  if (!s.ok()) { std::cerr << s.ToString() << "\n"; return 1; }
  std::string large(256*1024, 'x');
  s = db->Put(leveldb::WriteOptions(), "k1", large);
  if (!s.ok()) { std::cerr << s.ToString() << "\n"; return 2; }
  std::string got;
  s = db->Get(leveldb::ReadOptions(), "k1", &got);
  if (!s.ok() || got != large) { std::cerr << "first get failed: " << s.ToString() << " size=" << got.size() << "\n"; return 3; }
  db->CompactRange(nullptr, nullptr);
  delete db;
  db = nullptr;
  s = leveldb::DB::Open(options, dbname, &db);
  if (!s.ok()) { std::cerr << s.ToString() << "\n"; return 4; }
  got.clear();
  s = db->Get(leveldb::ReadOptions(), "k1", &got);
  if (!s.ok() || got != large) { std::cerr << "reopen get failed: " << s.ToString() << " size=" << got.size() << "\n"; return 5; }
  delete db;
  std::cout << "SMOKE_OK\n";
  return 0;
}
