// Live simplices of the zigzag: vertex tuples, lifespans and the keys that order them.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "hash_map.hpp"

namespace zzrips {

inline constexpr int MAX_DIM = 4;  // highest simplex dimension (homology up to dimension 3)
inline constexpr int MAX_VERTICES = MAX_DIM + 1;
inline constexpr int64_t MAX_STEP = (int64_t{1} << 20) - 1;

using Vertices = std::array<uint32_t, MAX_VERTICES>;

// A simplex's key orders the simplices by removal: the larger the key, the sooner the simplex
// leaves (earlier last step, then higher dimension, then larger slot). The simplex removed next
// always has the largest key of its dimension, which is what makes removals cheap.
inline uint64_t make_key(int32_t last, int dim, uint32_t slot) {
  return (static_cast<uint64_t>(MAX_STEP - last) << 43) | (static_cast<uint64_t>(dim) << 40) |
         slot;
}
inline uint32_t key_slot(uint64_t key) { return static_cast<uint32_t>(key & 0xffffffffULL); }

struct SimplexRecord {
  Vertices v{};
  int32_t last = -1;
  int8_t dim = -1;  // -1: free slot
};

class SimplexStore {
 public:
  // Slot of a live simplex with the given sorted vertices, or NONE.
  [[nodiscard]] uint32_t find(const uint32_t* v, int dim) const {
    if (table_.empty()) return NONE;
    size_t i = hash(v, dim) & mask_;
    while (true) {
      const uint32_t s = table_[i];
      if (s == NONE) return NONE;
      if (matches(records_[s], v, dim)) return s;
      i = (i + 1) & mask_;
    }
  }

  uint32_t add(const uint32_t* v, int dim, int32_t last) {
    if ((size_ + 1) * 2 > table_.size()) rehash(std::max<size_t>(64, table_.size() * 2));
    uint32_t slot;
    if (!free_.empty()) {
      slot = free_.back();
      free_.pop_back();
    } else {
      if (records_.size() >= NONE - 1) throw std::length_error("too many live simplices");
      slot = static_cast<uint32_t>(records_.size());
      records_.emplace_back();
    }
    SimplexRecord& r = records_[slot];
    std::fill(r.v.begin(), r.v.end(), 0u);
    std::copy(v, v + dim + 1, r.v.begin());
    r.dim = static_cast<int8_t>(dim);
    r.last = last;
    size_t i = hash(v, dim) & mask_;
    while (table_[i] != NONE) i = (i + 1) & mask_;
    table_[i] = slot;
    ++size_;
    return slot;
  }

  void remove(uint32_t slot) {
    SimplexRecord& r = records_[slot];
    size_t i = hash(r.v.data(), r.dim) & mask_;
    while (table_[i] != slot) i = (i + 1) & mask_;
    size_t j = i;
    while (true) {
      j = (j + 1) & mask_;
      const uint32_t s = table_[j];
      if (s == NONE) break;
      const size_t home = hash(records_[s].v.data(), records_[s].dim) & mask_;
      const bool stays = (i <= j) ? (i < home && home <= j) : (i < home || home <= j);
      if (!stays) {
        table_[i] = s;
        i = j;
      }
    }
    table_[i] = NONE;
    --size_;
    r.dim = -1;
    free_.push_back(slot);
  }

  [[nodiscard]] const SimplexRecord& operator[](uint32_t slot) const { return records_[slot]; }
  [[nodiscard]] uint64_t key(uint32_t slot) const {
    return make_key(records_[slot].last, records_[slot].dim, slot);
  }
  [[nodiscard]] size_t size() const { return size_; }
  [[nodiscard]] size_t bytes() const {
    return records_.capacity() * sizeof(SimplexRecord) + table_.capacity() * sizeof(uint32_t) +
           free_.capacity() * sizeof(uint32_t);
  }

 private:
  static size_t hash(const uint32_t* v, int dim) {
    uint64_t h = 0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(dim + 1);
    for (int i = 0; i <= dim; ++i) h = mix64(h ^ v[i]);
    return h;
  }
  static bool matches(const SimplexRecord& r, const uint32_t* v, int dim) {
    if (r.dim != dim) return false;
    for (int i = 0; i <= dim; ++i)
      if (r.v[i] != v[i]) return false;
    return true;
  }
  void rehash(size_t capacity) {
    table_.assign(capacity, NONE);
    mask_ = capacity - 1;
    for (uint32_t s = 0; s < records_.size(); ++s) {
      const SimplexRecord& r = records_[s];
      if (r.dim < 0) continue;
      size_t i = hash(r.v.data(), r.dim) & mask_;
      while (table_[i] != NONE) i = (i + 1) & mask_;
      table_[i] = s;
    }
  }

  std::vector<SimplexRecord> records_;
  std::vector<uint32_t> free_;
  std::vector<uint32_t> table_;
  size_t mask_ = 0;
  size_t size_ = 0;
};

}  // namespace zzrips
