// Zigzag of an explicit list of simplices with lifespans (a simplex may appear several times).
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "engine.hpp"

namespace zzrips {

// Simplex i has sizes[i] vertices (taken in turn from `vertices`) and is present on the steps
// first[i]..last[i].
inline void run_filtration(const uint32_t* vertices, const uint8_t* sizes, size_t n_simplices,
                           const int32_t* first, const int32_t* last, int32_t n_steps,
                           ZigzagEngine& engine, const std::function<void(int32_t)>& on_step) {
  if (n_steps < 1 || n_steps > MAX_STEP) throw std::invalid_argument("invalid number of steps");
  std::vector<size_t> offset(n_simplices + 1, 0);
  for (size_t i = 0; i < n_simplices; ++i) {
    if (sizes[i] < 1 || sizes[i] > MAX_VERTICES)
      throw std::invalid_argument("simplices need 1 to " + std::to_string(MAX_VERTICES) +
                                  " vertices");
    if (first[i] < 0 || last[i] < first[i] || last[i] >= n_steps)
      throw std::invalid_argument("every simplex needs 0 <= first <= last < n_steps");
    offset[i + 1] = offset[i] + sizes[i];
  }
  std::vector<uint32_t> sorted(vertices, vertices + offset[n_simplices]);
  for (size_t i = 0; i < n_simplices; ++i) {
    std::sort(sorted.begin() + offset[i], sorted.begin() + offset[i + 1]);
    if (std::adjacent_find(sorted.begin() + offset[i], sorted.begin() + offset[i + 1]) !=
        sorted.begin() + offset[i + 1])
      throw std::invalid_argument("a simplex has a repeated vertex");
  }
  std::vector<size_t> order(n_simplices);
  std::iota(order.begin(), order.end(), size_t{0});
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return first[a] != first[b] ? first[a] < first[b] : sizes[a] < sizes[b];
  });
  size_t next = 0;
  for (int32_t k = 0; k < n_steps; ++k) {
    if (k > 0) engine.remove_expiring(k);
    for (; next < n_simplices && first[order[next]] == k; ++next) {
      const size_t i = order[next];
      engine.insert(sorted.data() + offset[i], sizes[i] - 1, last[i], k);
    }
    engine.end_step(k);
    on_step(k);
  }
  engine.finish(n_steps);
}

}  // namespace zzrips
