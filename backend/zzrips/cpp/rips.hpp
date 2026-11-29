// Zigzag of Vietoris-Rips complexes of a point cloud whose points have lifespans.
//
// Point i is a vertex on the steps first[i]..last[i]. The complex at step k is the Vietoris-Rips
// complex at scale epsilon (edge length) of the points present at k, up to dimension max_dim + 1.
// A simplex is present while all its vertices are, so it starts at the largest first step of its
// vertices and ends at the smallest last step.
//
// The complexes are streamed: only the live simplices and the epsilon-graph of the live points are
// kept. Entering step k, the simplices of the points that left are removed, then the points that
// enter are joined to the live points within epsilon (kd-tree), and the new simplices (the cliques
// that contain an entering point) are inserted, faces first.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <vector>

#include "engine.hpp"
#include "kdtree.hpp"

namespace zzrips {

struct RipsStats {
  uint64_t edges = 0;
  uint64_t max_live_points = 0;
};

class RipsStream {
 public:
  RipsStream(const double* points, size_t n, size_t m, const int32_t* first, const int32_t* last,
             int32_t n_steps, double epsilon, int top_dim, bool shortcuts = true)
      : points_(points), n_(n), m_(m), first_(first), last_(last), n_steps_(n_steps),
        r2_(epsilon * epsilon), top_dim_(top_dim), shortcuts_(shortcuts) {
    if (n_steps < 1 || n_steps > MAX_STEP) throw std::invalid_argument("invalid number of steps");
    if (!(epsilon >= 0) || !std::isfinite(epsilon))
      throw std::invalid_argument("epsilon must be a finite non-negative number");
    if (n >= NONE) throw std::invalid_argument("too many points");
    for (size_t i = 0; i < n * m; ++i)
      if (!std::isfinite(points[i])) throw std::invalid_argument("points must be finite");
    enter_.resize(n_steps);
    for (size_t i = 0; i < n; ++i) {
      if (first[i] < 0 || last[i] < first[i] || last[i] >= n_steps)
        throw std::invalid_argument("every point needs 0 <= first <= last < n_steps");
      enter_[first[i]].push_back(static_cast<uint32_t>(i));
    }
    adj_.resize(n);
    pos_.resize(n);
  }

  // Streams the whole zigzag into the engine; on_step(k) runs after every step, and also during
  // long steps (with the last finished step), so that a stop request is not delayed by them.
  void run(ZigzagEngine& engine, const std::function<void(int32_t)>& on_step) {
    engine_ = &engine;
    poll_ = &on_step;
    std::vector<uint32_t> leaving;
    for (int32_t k = 0; k < n_steps_; ++k) {
      finished_ = k - 1;
      if (k > 0) {
        engine.remove_expiring(k);
        leaving.clear();
        for (uint32_t u : live_)
          if (last_[u] == k - 1) leaving.push_back(u);
        for (uint32_t u : leaving) drop_point(u);
      }
      if (!enter_[k].empty()) enter(engine, k);
      std::vector<uint32_t>().swap(enter_[k]);
      engine.set_external_bytes(bytes());
      engine.end_step(k);
      on_step(k);
    }
    engine.finish(n_steps_);
  }

  [[nodiscard]] const RipsStats& stats() const { return stats_; }

 private:
  void drop_point(uint32_t u) {
    for (uint32_t w : adj_[u]) {
      auto& list = adj_[w];
      auto it = std::lower_bound(list.begin(), list.end(), u);
      if (it != list.end() && *it == u) list.erase(it);
    }
    adj_bytes_ -= adj_[u].capacity() * sizeof(uint32_t);
    std::vector<uint32_t>().swap(adj_[u]);
    const uint32_t at = pos_[u];
    live_[at] = live_.back();
    pos_[live_[at]] = at;
    live_.pop_back();
  }

  void enter(ZigzagEngine& engine, int32_t k) {
    const std::vector<uint32_t>& entering = enter_[k];
    for (uint32_t v : entering) {
      pos_[v] = static_cast<uint32_t>(live_.size());
      live_.push_back(v);
    }
    stats_.max_live_points = std::max<uint64_t>(stats_.max_live_points, live_.size());
    tree_.build(points_, m_, live_);

    touched_.clear();
    for (uint32_t v : entering) {
      auto& nb = adj_[v];
      tree_.radius(points_ + static_cast<size_t>(v) * m_, r2_, [&](uint32_t u) {
        if (u != v) nb.push_back(u);
      });
      std::sort(nb.begin(), nb.end());
      for (uint32_t u : nb) {
        if (first_[u] == k) {
          if (u > v) ++stats_.edges;
          continue;
        }
        ++stats_.edges;
        adj_[u].push_back(v);
        touched_.push_back(u);
      }
    }
    std::sort(touched_.begin(), touched_.end());
    touched_.erase(std::unique(touched_.begin(), touched_.end()), touched_.end());
    for (uint32_t u : touched_) std::sort(adj_[u].begin(), adj_[u].end());
    adj_bytes_ = 0;
    for (uint32_t u : live_) adj_bytes_ += adj_[u].capacity() * sizeof(uint32_t);

    // Cliques that contain an entering point, each found from its smallest entering point v:
    // the other vertices are neighbours of v that are old or larger than v.
    for (auto& b : batch_) b.clear();
    for (uint32_t v : entering) {
      uint32_t vv[1] = {v};
      engine.insert(vv, 0, last_[v], k);
      if (top_dim_ == 0) continue;
      cand_[0].clear();
      for (uint32_t u : adj_[v])
        if (first_[u] != k || u > v) cand_[0].push_back(u);
      clique_[0] = v;
      extend(1, k);
    }
    engine.set_external_bytes(bytes());
    for (int d = 1; d <= top_dim_; ++d) {
      const std::vector<uint32_t>& b = batch_[d];
      for (size_t i = 0; i < b.size(); i += d + 1) {
        int32_t last = last_[b[i]];
        for (int j = 1; j <= d; ++j) last = std::min(last, last_[b[i + j]]);
        tick();
        if (shortcuts_) {
          if (engine.contains(b.data() + i, d)) continue;  // inserted with a face
          if (d < top_dim_ && insert_with_coface(engine, b.data() + i, d, last, k)) continue;
          if (d == top_dim_) {
            if (certified(engine, b.data() + i, last, k)) {
              engine.skip_certified();
              continue;
            }
          }
        }
        engine.insert(b.data() + i, d, last, k);
      }
    }
  }

  // Every 2^20 simplices of a step: memory check (the batch of a step can be large) and poll.
  void tick() {
    if ((++work_ & 0xfffff) != 0) return;
    engine_->set_external_bytes(bytes());
    engine_->check_budget();
    if (finished_ >= 0) (*poll_)(finished_);
  }

  // Inserts the new simplex s (dimension d below the top) together with a coface s + x whose other
  // facets are present, an elementary expansion (see ZigzagEngine::insert_pair).
  bool insert_with_coface(ZigzagEngine& engine, const uint32_t* s, int d, int32_t last, int32_t k) {
    int smallest = 0;
    for (int j = 1; j <= d; ++j)
      if (adj_[s[j]].size() < adj_[s[smallest]].size()) smallest = j;
    int tries = 0;
    for (uint32_t x : adj_[s[smallest]]) {
      bool common = true;
      for (int j = 0; j <= d && common; ++j)
        if (j != smallest) common = std::binary_search(adj_[s[j]].begin(), adj_[s[j]].end(), x);
      if (!common) continue;
      uint32_t coface[MAX_VERTICES];
      with_point(s, d, MAX_VERTICES, x, coface);
      if (engine.contains(coface, d + 1)) continue;
      bool present = true;
      for (int skip = 0; skip <= d && present; ++skip) {
        uint32_t facet[MAX_VERTICES];
        with_point(s, d, skip, x, facet);
        present = engine.contains(facet, d);
      }
      if (present) {
        engine.insert_pair(s, d, last, coface, std::min(last, last_[x]), k);
        return true;
      }
      if (++tries == MAX_CERTIFICATE_TRIES) return false;
    }
    return false;
  }

  // out = sorted(s[0..d] without s[skip], plus x); skip outside 0..d keeps every point of s.
  static void with_point(const uint32_t* s, int d, int skip, uint32_t x, uint32_t* out) {
    int size = 0;
    bool placed = false;
    for (int j = 0; j <= d; ++j) {
      if (j == skip) continue;
      if (!placed && x < s[j]) {
        out[size++] = x;
        placed = true;
      }
      out[size++] = s[j];
    }
    if (!placed) out[size++] = x;
  }

  // A top-dimensional simplex t can be left out when some live point x, adjacent to all of t and
  // staying at least as long, cones its boundary off: d(t) is the sum of the boundaries of the
  // simplices x + f (f a facet of t), which are present during t's whole life. If each of them was
  // processed before t (kept, or left out on the same grounds), d(t) bounds at every step of t's
  // life in the simplices that are kept, by induction on the processing order. Leaving t out then
  // changes no homology below the top dimension, naturally in the inclusions, so the zigzag
  // barcodes below the top dimension stay the same.
  bool certified(const ZigzagEngine& engine, const uint32_t* t, int32_t last, int32_t k) const {
    const int d = top_dim_;
    int smallest = 0;
    for (int j = 1; j <= d; ++j)
      if (adj_[t[j]].size() < adj_[t[smallest]].size()) smallest = j;
    int tries = 0;
    for (uint32_t x : adj_[t[smallest]]) {
      if (last_[x] < last) continue;
      bool common = true;
      for (int j = 0; j <= d && common; ++j)
        if (j != smallest) common = std::binary_search(adj_[t[j]].begin(), adj_[t[j]].end(), x);
      if (!common) continue;
      bool earlier = true;
      for (int skip = 0; skip <= d && earlier; ++skip) {
        uint32_t cone[MAX_VERTICES];
        with_point(t, d, skip, x, cone);
        earlier = processed_before(cone, t, k) || engine.contains(cone, d);
      }
      if (earlier) return true;
      if (++tries == MAX_CERTIFICATE_TRIES) return false;
    }
    return false;
  }

  // Whether the top-dimensional simplex s is processed before t (both sorted). Simplices without
  // an entering point were processed in earlier steps; the others in the order of the batch: by
  // smallest entering point (the anchor), then by their other points in increasing order.
  bool processed_before(const uint32_t* s, const uint32_t* t, int32_t k) const {
    const int d = top_dim_;
    int as = -1, at = -1;
    for (int j = 0; j <= d && as < 0; ++j)
      if (first_[s[j]] == k) as = j;
    if (as < 0) return true;
    for (int j = 0; j <= d && at < 0; ++j)
      if (first_[t[j]] == k) at = j;
    if (s[as] != t[at]) return s[as] < t[at];
    for (int i = 0, j = 0; i <= d && j <= d; ++i, ++j) {
      if (i == as) ++i;
      if (j == at) ++j;
      if (i > d || j > d) break;
      if (s[i] != t[j]) return s[i] < t[j];
    }
    return false;
  }

  static constexpr int MAX_CERTIFICATE_TRIES = 64;

  // clique_[0..size-1] is a clique (its anchor, then increasing points); cand_[size-1] are its
  // common neighbours that may extend it, in increasing order.
  void extend(int size, int32_t k) {
    const std::vector<uint32_t>& cand = cand_[size - 1];
    for (size_t i = 0; i < cand.size(); ++i) {
      const uint32_t u = cand[i];
      clique_[size] = u;
      uint32_t sorted[MAX_VERTICES];
      with_point(clique_ + 1, size - 1, MAX_VERTICES, clique_[0], sorted);
      batch_[size].insert(batch_[size].end(), sorted, sorted + size + 1);
      tick();
      if (size < top_dim_) {
        std::vector<uint32_t>& next = cand_[size];
        next.clear();
        const auto& nu = adj_[u];
        auto a = cand.begin() + static_cast<std::ptrdiff_t>(i) + 1;
        auto b = nu.begin();
        while (a != cand.end() && b != nu.end()) {
          if (*a < *b) {
            ++a;
          } else if (*b < *a) {
            ++b;
          } else {
            next.push_back(*a);
            ++a;
            ++b;
          }
        }
        if (!next.empty()) extend(size + 1, k);
      }
    }
  }

  [[nodiscard]] uint64_t bytes() const {
    uint64_t b = adj_bytes_ + tree_.bytes() + live_.capacity() * sizeof(uint32_t) +
                 adj_.capacity() * sizeof(std::vector<uint32_t>);
    for (const auto& v : batch_) b += v.capacity() * sizeof(uint32_t);
    return b;
  }

  const double* points_;
  size_t n_, m_;
  const int32_t* first_;
  const int32_t* last_;
  int32_t n_steps_;
  double r2_;
  int top_dim_;
  bool shortcuts_;

  std::vector<std::vector<uint32_t>> enter_;
  std::vector<std::vector<uint32_t>> adj_;  // epsilon-graph of the live points, sorted
  std::vector<uint32_t> live_;
  std::vector<uint32_t> pos_;  // index of each live point in live_
  std::vector<uint32_t> touched_;
  uint64_t adj_bytes_ = 0;
  KdTree tree_;
  std::vector<uint32_t> batch_[MAX_VERTICES];
  std::vector<uint32_t> cand_[MAX_VERTICES];
  uint32_t clique_[MAX_VERTICES] = {};
  RipsStats stats_;
  ZigzagEngine* engine_ = nullptr;
  const std::function<void(int32_t)>* poll_ = nullptr;
  int32_t finished_ = -1;  // last finished step
  uint64_t work_ = 0;
};

}  // namespace zzrips
