// GUDHI's streaming zigzag persistence (Gudhi::zigzag_persistence::Zigzag_persistence, an
// implementation of Maria and Oudot's algorithm) on a .zzs zigzag.
//
// usage: gudhi_zz input.zzs bars.txt
// Prints one JSON line: seconds and memory of the computation only (reading the file, ordering
// the operations and finding the faces of every simplex happen before the clock starts).
#include <array>
#include <iostream>
#include <unordered_map>

#include <gudhi/zigzag_persistence.h>

#include "zzs.hpp"

using ZP = Gudhi::zigzag_persistence::Zigzag_persistence<>;

namespace {
struct Key {
  std::array<uint32_t, 4> v{};
  bool operator==(const Key& o) const { return v == o.v; }
};
struct KeyHash {
  size_t operator()(const Key& k) const {
    uint64_t h = 1469598103934665603ull;
    for (uint32_t x : k.v) h = (h ^ x) * 1099511628211ull;
    return h;
  }
};
Key key(const zzs::Input& in, uint64_t i, int skip = -1) {
  Key k;
  k.v.fill(UINT32_MAX);
  int j = 0;
  for (int t = 0; t <= in.dim[i]; ++t)
    if (t != skip) k.v[j++] = in.verts[in.offset[i] + t];
  return k;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) return std::cerr << "usage: gudhi_zz input.zzs bars.txt\n", 2;
  const double rss_start = zzs::status_mib("VmRSS");
  zzs::Input in = zzs::read(argv[1]);
  const uint64_t n = in.dim.size();
  if (in.max_dim + 1 > 3) return std::cerr << "dimension too high\n", 2;
  // Faces of every simplex, as simplex indices.
  std::vector<uint64_t> face_offset(n + 1, 0);
  for (uint64_t i = 0; i < n; ++i) face_offset[i + 1] = face_offset[i] + (in.dim[i] ? in.dim[i] + 1 : 0);
  std::vector<uint64_t> faces(face_offset[n]);
  {
    std::unordered_map<Key, uint64_t, KeyHash> index;
    index.reserve(n);
    for (uint64_t i = 0; i < n; ++i) index.emplace(key(in, i), i);
    for (uint64_t i = 0; i < n; ++i)
      for (int t = 0; in.dim[i] && t <= in.dim[i]; ++t) faces[face_offset[i] + t] = index.at(key(in, i, t));
  }
  std::vector<zzs::Op> ops;
  std::vector<uint64_t> end_of_step;
  zzs::operations(in, ops, end_of_step);
  std::vector<ZP::Index> arrow(n, 0);
  std::vector<ZP::Index> boundary;
  boundary.reserve(4);
  std::vector<std::tuple<int, int, int>> bars;
  const double rss_input = zzs::status_mib("VmRSS");
  zzs::reset_peak();

  const double t0 = zzs::now();
  std::vector<std::tuple<int, uint64_t, uint64_t>> raw;  // dimension, first and last op count alive
  ZP zp([&](int d, ZP::Index b, ZP::Index e) { raw.emplace_back(d, b + 1, e); });
  ZP::Index a = 0;
  for (const zzs::Op& op : ops) {
    if (op.insert) {
      boundary.clear();
      for (uint64_t f = face_offset[op.simplex]; f < face_offset[op.simplex + 1]; ++f) boundary.push_back(arrow[faces[f]]);
      std::sort(boundary.begin(), boundary.end());
      zp.insert_cell(boundary, in.dim[op.simplex]);
      arrow[op.simplex] = a;
    } else {
      zp.remove_cell(arrow[op.simplex]);
    }
    ++a;
  }
  zp.get_current_infinite_intervals([&](int d, ZP::Index b) { raw.emplace_back(d, b + 1, ops.size()); });
  const double seconds = zzs::now() - t0;
  const double peak = zzs::status_mib("VmHWM");

  for (auto [d, lo, hi] : raw) {
    int birth, death;
    if (d <= static_cast<int>(in.max_dim) && lo <= hi && zzs::to_steps(end_of_step, lo, hi, birth, death))
      bars.emplace_back(d, birth, death);
  }
  zzs::write_bars(argv[2], bars);
  std::printf(
      "{\"engine\": \"gudhi\", \"seconds\": %.3f, \"peak_mib\": %.1f, \"net_mib\": %.1f, \"input_mib\": %.1f, "
      "\"simplices\": %llu, \"operations\": %zu, \"bars\": %zu}\n",
      seconds, peak, peak - rss_input, rss_input - rss_start, static_cast<unsigned long long>(n), ops.size(),
      bars.size());
}
