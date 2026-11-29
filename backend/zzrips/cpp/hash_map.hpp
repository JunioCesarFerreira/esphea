// Open-addressing hash maps used by the engine (linear probing, backward-shift deletion).
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace zzrips {

inline constexpr uint32_t NONE = ~uint32_t{0};

inline uint64_t mix64(uint64_t x) {  // splitmix64 finaliser
  x ^= x >> 30;
  x *= 0xbf58476d1ce4e5b9ULL;
  x ^= x >> 27;
  x *= 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return x;
}

// Map from 64-bit keys to 32-bit values. The all-ones key is reserved.
class KeyMap {
 public:
  static constexpr uint64_t EMPTY = ~uint64_t{0};

  KeyMap() { rehash(16); }

  [[nodiscard]] uint32_t find(uint64_t key) const {
    size_t i = mix64(key) & mask_;
    while (true) {
      const Slot& s = slots_[i];
      if (s.key == key) return s.value;
      if (s.key == EMPTY) return NONE;
      i = (i + 1) & mask_;
    }
  }

  // Inserts a key that is not present.
  void insert(uint64_t key, uint32_t value) {
    if ((size_ + 1) * 4 > slots_.size() * 3) rehash(slots_.size() * 2);
    size_t i = mix64(key) & mask_;
    while (slots_[i].key != EMPTY) i = (i + 1) & mask_;
    slots_[i] = {key, value};
    ++size_;
  }

  // Changes the value of a key that is present.
  void assign(uint64_t key, uint32_t value) {
    size_t i = mix64(key) & mask_;
    while (slots_[i].key != key) {
      if (slots_[i].key == EMPTY) throw std::logic_error("KeyMap::assign: missing key");
      i = (i + 1) & mask_;
    }
    slots_[i].value = value;
  }

  bool erase(uint64_t key) {
    size_t i = mix64(key) & mask_;
    while (slots_[i].key != key) {
      if (slots_[i].key == EMPTY) return false;
      i = (i + 1) & mask_;
    }
    size_t j = i;
    while (true) {
      j = (j + 1) & mask_;
      if (slots_[j].key == EMPTY) break;
      const size_t home = mix64(slots_[j].key) & mask_;
      const bool stays = (i <= j) ? (i < home && home <= j) : (i < home || home <= j);
      if (!stays) {
        slots_[i] = slots_[j];
        i = j;
      }
    }
    slots_[i].key = EMPTY;
    --size_;
    if (slots_.size() > 64 && size_ * 8 < slots_.size()) rehash(slots_.size() / 2);
    return true;
  }

  void clear() {
    std::vector<Slot>().swap(slots_);
    rehash(16);
  }

  [[nodiscard]] size_t size() const { return size_; }
  [[nodiscard]] size_t bytes() const { return slots_.capacity() * sizeof(Slot); }

 private:
  struct Slot {
    uint64_t key;
    uint32_t value;
  };

  void rehash(size_t capacity) {
    std::vector<Slot> old;
    old.swap(slots_);
    slots_.assign(capacity, Slot{EMPTY, 0});
    mask_ = capacity - 1;
    size_ = 0;
    for (const Slot& s : old)
      if (s.key != EMPTY) insert(s.key, s.value);
  }

  std::vector<Slot> slots_;
  size_t mask_ = 0;
  size_t size_ = 0;
};

}  // namespace zzrips
