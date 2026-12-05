// FastZigzag (Dey and Hou, ESA 2022; reference implementation with PHAT) on a .zzs zigzag.
//
// usage: fzz_zz input.zzs bars.txt
// Prints one JSON line: seconds and memory of the computation only (reading the file and
// building the operation list happen before the clock starts).
#include <iostream>

#include "fzz.h"
#include "zzs.hpp"

int main(int argc, char** argv) {
  if (argc != 3) return std::cerr << "usage: fzz_zz input.zzs bars.txt\n", 2;
  const double rss_start = zzs::status_mib("VmRSS");
  zzs::Input in = zzs::read(argv[1]);
  std::vector<zzs::Op> ops;
  std::vector<uint64_t> end_of_step;
  zzs::operations(in, ops, end_of_step);
  std::vector<FZZ::Simplex> simp;
  std::vector<bool> insert;
  simp.reserve(ops.size()), insert.reserve(ops.size());
  for (const zzs::Op& op : ops) {
    const uint64_t o = in.offset[op.simplex];
    simp.emplace_back(in.verts.begin() + o, in.verts.begin() + o + in.dim[op.simplex] + 1);
    insert.push_back(op.insert);
  }
  const uint32_t max_dim = in.max_dim;
  const size_t n = in.dim.size();
  in = zzs::Input{};  // the engine gets its own copy of the operations
  std::vector<std::tuple<FZZ::Integer, FZZ::Integer, FZZ::Integer>> pers;
  const double rss_input = zzs::status_mib("VmRSS");
  zzs::reset_peak();

  const double t0 = zzs::now();
  FZZ::FastZigzag fzz;
  fzz.compute(simp, insert, &pers);
  const double seconds = zzs::now() - t0;
  const double peak = zzs::status_mib("VmHWM");

  // FastZigzag: K_0 is empty, operation i (1-based) yields K_i, a bar (b, d, p) is alive on K_b .. K_d.
  std::vector<std::tuple<int, int, int>> bars;
  for (auto [b, d, p] : pers) {
    int birth, death;
    if (p <= static_cast<int>(max_dim) && zzs::to_steps(end_of_step, b, d, birth, death)) bars.emplace_back(p, birth, death);
  }
  zzs::write_bars(argv[2], bars);
  std::printf(
      "{\"engine\": \"fzz\", \"seconds\": %.3f, \"peak_mib\": %.1f, \"net_mib\": %.1f, \"input_mib\": %.1f, "
      "\"simplices\": %zu, \"operations\": %zu, \"bars\": %zu}\n",
      seconds, peak, peak - rss_input, rss_input - rss_start, n, ops.size(), bars.size());
}
