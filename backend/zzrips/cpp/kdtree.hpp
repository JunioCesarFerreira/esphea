// Static kd-tree for fixed-radius neighbour queries (squared Euclidean distance <= r^2).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace zzrips {

class KdTree {
 public:
  // Builds the tree over the points ids[i] of the row-major array `points` (m coordinates).
  void build(const double* points, size_t m, const std::vector<uint32_t>& ids) {
    m_ = m;
    ids_ = ids;
    nodes_.clear();
    coords_.resize(ids_.size() * m_);
    if (ids_.empty()) return;
    order_.resize(ids_.size());
    for (size_t i = 0; i < ids_.size(); ++i) order_[i] = static_cast<uint32_t>(i);
    source_ = points;
    build_node(0, static_cast<uint32_t>(ids_.size()));
    std::vector<uint32_t> sorted(ids_.size());
    for (size_t i = 0; i < ids_.size(); ++i) {
      sorted[i] = ids_[order_[i]];
      std::copy_n(points + static_cast<size_t>(sorted[i]) * m_, m_, coords_.data() + i * m_);
    }
    ids_.swap(sorted);
    source_ = nullptr;
  }

  // Calls f(id) for every point within squared distance r2 of q.
  template <class F>
  void radius(const double* q, double r2, F&& f) const {
    if (nodes_.empty()) return;
    uint32_t stack[128];
    int top = 0;
    stack[top++] = 0;
    while (top > 0) {
      const Node& node = nodes_[stack[--top]];
      if (node.left == NONE_NODE) {
        for (uint32_t i = node.begin; i < node.end; ++i) {
          const double* p = coords_.data() + static_cast<size_t>(i) * m_;
          double d = 0;
          size_t k = 0;
          for (; k < m_; ++k) {
            const double t = p[k] - q[k];
            d += t * t;
            if (d > r2) break;
          }
          if (k == m_) f(ids_[i]);
        }
        continue;
      }
      const double diff = q[node.dim] - node.split;
      const uint32_t near = diff < 0 ? node.left : node.right;
      const uint32_t far = diff < 0 ? node.right : node.left;
      if (diff * diff <= r2) stack[top++] = far;
      stack[top++] = near;
    }
  }

  [[nodiscard]] size_t bytes() const {
    return nodes_.capacity() * sizeof(Node) + coords_.capacity() * sizeof(double) +
           (ids_.capacity() + order_.capacity()) * sizeof(uint32_t);
  }

 private:
  static constexpr uint32_t NONE_NODE = ~uint32_t{0};
  static constexpr uint32_t LEAF = 16;

  struct Node {
    uint32_t begin, end;
    uint32_t left = NONE_NODE, right = NONE_NODE;
    uint32_t dim = 0;
    double split = 0;
  };

  double coord(uint32_t i, size_t k) const {
    return source_[static_cast<size_t>(ids_[order_[i]]) * m_ + k];
  }

  uint32_t build_node(uint32_t begin, uint32_t end) {
    const auto index = static_cast<uint32_t>(nodes_.size());
    nodes_.push_back(Node{begin, end});
    if (end - begin <= LEAF) return index;
    size_t best = 0;
    double spread = -1;
    for (size_t k = 0; k < m_; ++k) {
      double lo = coord(begin, k), hi = lo;
      for (uint32_t i = begin + 1; i < end; ++i) {
        const double x = coord(i, k);
        lo = std::min(lo, x);
        hi = std::max(hi, x);
      }
      if (hi - lo > spread) {
        spread = hi - lo;
        best = k;
      }
    }
    if (spread <= 0) return index;  // all points equal: keep a (large) leaf
    const uint32_t mid = begin + (end - begin) / 2;
    std::nth_element(order_.begin() + begin, order_.begin() + mid, order_.begin() + end,
                     [&](uint32_t a, uint32_t b) {
                       return source_[static_cast<size_t>(ids_[a]) * m_ + best] <
                              source_[static_cast<size_t>(ids_[b]) * m_ + best];
                     });
    const double split = coord(mid, best);
    const uint32_t left = build_node(begin, mid);
    const uint32_t right = build_node(mid, end);
    nodes_[index].left = left;
    nodes_[index].right = right;
    nodes_[index].dim = static_cast<uint32_t>(best);
    nodes_[index].split = split;
    return index;
  }

  size_t m_ = 0;
  const double* source_ = nullptr;
  std::vector<uint32_t> ids_;
  std::vector<uint32_t> order_;
  std::vector<Node> nodes_;
  std::vector<double> coords_;
};

}  // namespace zzrips
