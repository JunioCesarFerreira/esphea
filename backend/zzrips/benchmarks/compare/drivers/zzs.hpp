// Shared input, operation order, measurement and output of the C++ benchmark drivers.
//
// A .zzs file holds an explicit zigzag: every simplex with the first and last step it is present
// on (written by sequences.py). All engines get the same simplex-wise sequence of operations, in the
// order zzrips and Dionysus use: entering step k, the simplices whose last step is k - 1 are
// removed (higher dimensions first), then the simplices whose first step is k are inserted (lower
// dimensions first). Bars are reported on steps: a bar is kept when it is alive on at least one
// step complex, as [birth, death) with death = n_steps when it is alive at the end.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace zzs {

struct Input {
  uint32_t n_steps = 0, max_dim = 0;
  std::vector<uint8_t> dim;
  std::vector<int32_t> first, last;
  std::vector<uint64_t> offset;  // simplex i has vertices verts[offset[i] .. offset[i] + dim[i]]
  std::vector<uint32_t> verts;
};

inline Input read(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  char magic[4];
  f.read(magic, 4);
  if (std::memcmp(magic, "ZZS1", 4) != 0) throw std::runtime_error("not a ZZS1 file");
  Input in;
  uint64_t n = 0, nv = 0;
  f.read(reinterpret_cast<char*>(&in.n_steps), 4);
  f.read(reinterpret_cast<char*>(&in.max_dim), 4);
  f.read(reinterpret_cast<char*>(&n), 8);
  f.read(reinterpret_cast<char*>(&nv), 8);
  in.dim.resize(n), in.first.resize(n), in.last.resize(n), in.verts.resize(nv), in.offset.resize(n);
  f.read(reinterpret_cast<char*>(in.dim.data()), n);
  f.read(reinterpret_cast<char*>(in.first.data()), 4 * n);
  f.read(reinterpret_cast<char*>(in.last.data()), 4 * n);
  f.read(reinterpret_cast<char*>(in.verts.data()), 4 * nv);
  uint64_t o = 0;
  for (uint64_t i = 0; i < n; ++i) in.offset[i] = o, o += in.dim[i] + 1u;
  if (o != nv) throw std::runtime_error("vertex count mismatch");
  return in;
}

struct Op {
  uint64_t simplex;
  bool insert;
};

// Operations in zigzag order and, for every step s, the number of operations done when the
// sequence reaches the complex of step s (end_of_step[s]).
inline void operations(const Input& in, std::vector<Op>& ops, std::vector<uint64_t>& end_of_step) {
  const uint64_t n = in.dim.size();
  std::vector<uint64_t> by_first(n), by_last(n);
  for (uint64_t i = 0; i < n; ++i) by_first[i] = by_last[i] = i;
  std::stable_sort(by_first.begin(), by_first.end(), [&](uint64_t a, uint64_t b) {
    return std::tie(in.first[a], in.dim[a]) < std::tie(in.first[b], in.dim[b]);
  });
  std::stable_sort(by_last.begin(), by_last.end(), [&](uint64_t a, uint64_t b) {
    return in.last[a] != in.last[b] ? in.last[a] < in.last[b] : in.dim[a] > in.dim[b];
  });
  ops.clear(), ops.reserve(2 * n);
  end_of_step.assign(in.n_steps, 0);
  uint64_t a = 0, r = 0;
  for (uint32_t s = 0; s < in.n_steps; ++s) {
    while (r < n && in.last[by_last[r]] == static_cast<int32_t>(s) - 1) ops.push_back({by_last[r++], false});
    while (a < n && in.first[by_first[a]] == static_cast<int32_t>(s)) ops.push_back({by_first[a++], true});
    end_of_step[s] = ops.size();
  }
}

// A bar alive after the operations lo .. hi (1-based counts of operations done, inclusive)
// mapped to steps; returns false when it is alive on no step complex.
inline bool to_steps(const std::vector<uint64_t>& end_of_step, uint64_t lo, uint64_t hi, int& birth, int& death) {
  auto b = std::lower_bound(end_of_step.begin(), end_of_step.end(), lo);
  auto d = std::upper_bound(end_of_step.begin(), end_of_step.end(), hi);
  birth = static_cast<int>(b - end_of_step.begin());
  death = static_cast<int>(d - end_of_step.begin());
  return birth < death;
}

inline double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Resident and peak resident memory in MiB; reset_peak() sets the peak to the current RSS.
inline double status_mib(const char* key) {
  std::ifstream f("/proc/self/status");
  std::string line;
  const size_t k = std::strlen(key);
  while (std::getline(f, line))
    if (line.compare(0, k, key) == 0 && line[k] == ':') return std::stod(line.substr(k + 1)) / 1024.0;
  return -1;
}
inline void reset_peak() {
  std::ofstream f("/proc/self/clear_refs");
  f << "5";
}

inline void write_bars(const std::string& path, const std::vector<std::tuple<int, int, int>>& bars) {
  FILE* f = std::fopen(path.c_str(), "w");
  for (auto [p, b, d] : bars) std::fprintf(f, "%d %d %d\n", p, b, d);
  std::fclose(f);
}

}  // namespace zzs
