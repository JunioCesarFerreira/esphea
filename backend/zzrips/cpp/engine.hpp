// Streaming zigzag persistence over Z/2 for zigzags whose removals are known in advance.
//
// The zigzag K_0 <-> K_1 <-> ... <-> K_{n-1} is fed transition by transition: entering step k,
// the simplices whose last step is k - 1 are removed (cofaces first), then the simplices that
// start at k are inserted (faces first). A simplex can come back after it left.
//
// For every dimension p the engine keeps a basis of the chain group C_p(K) of the current complex,
// made of three kinds of columns:
//   * Cycle:    z, a cycle whose class is a basis vector of H_p(K) (one per live bar);
//   * Boundary: b = d(c), a cycle paired with a Chain column c of dimension p + 1;
//   * Chain:    c, a chain paired with the Boundary column d(c) of dimension p - 1.
// Cycle and Boundary columns together span Z_p(K), Boundary columns span B_p(K). The classes of
// the Cycle columns form a basis compatible with the right filtration of Carlsson, de Silva and
// Morozov (2009): every Cycle column has an order, births on forward arrows take the top order,
// births on backward arrows the bottom one, and the basis is only changed by adding a column to a
// column of higher order (Boundary columns are below every Cycle column).
//
// Simplices are ordered by a key that grows with how soon they leave (see make_key). The Cycle and
// Boundary columns of a dimension are in echelon form: distinct lowest entries (the largest key).
// Chains are only filed by lowest entry. The simplex removed next has the largest key of its
// dimension, so it is the lowest entry of at most one cycle-space column and of exactly the chains
// that contain it: a removal costs no search, which is where the advance knowledge of the removals
// is used, and chains need no echelon form (which would cascade additions through them).
//
//   insert s:  reduce d(s) in the cycle space. If it is a boundary, s + (chains of the boundaries
//              used) is a new cycle: a bar is born (top order). Otherwise the class of d(s) is the
//              sum of the bar classes J used: the bar of J with the highest order dies, its column
//              becomes the boundary d(s + chains), paired with that new chain.
//   remove s:  if s is in a Cycle column z, the bar of z dies (backward arrow) after the chains
//              that contain s receive z. Otherwise the shortest chain c that contains s is added
//              (with its boundary) to the others that do: removing s leaves the boundary b of c a
//              cycle that no longer bounds, a bar is born with b as its cycle (bottom order).
//
// Over many steps the chains accumulate the cycles they receive and the reductions slow down
// (by an order of magnitude on long evolutionary runs). The Boundary and Chain columns carry no
// bar, so any basis of the boundaries with their chains will do: from time to time they are
// computed afresh for the current complex, and the Cycle columns are settled again among them
// (receiving boundaries does not change their classes). See maybe_rebuild.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "hash_map.hpp"
#include "simplex_store.hpp"

namespace zzrips {

class BudgetExceeded : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

class Interrupted : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct Bar {
  int32_t dim;
  int32_t birth;
  int32_t death;  // -1 while alive
};

struct EngineStats {
  uint64_t inserted = 0;          // simplices held by the engine
  uint64_t removed = 0;
  uint64_t max_live = 0;          // largest number of simplices held at once
  uint64_t column_additions = 0;
  uint64_t peak_bytes = 0;
  uint64_t max_column = 0;        // longest column
  uint64_t pairs = 0;             // elementary expansions inserted at once
  uint64_t forgotten = 0;         // top-dimensional simplices found unnecessary after reduction
  uint64_t certified = 0;         // top-dimensional simplices left out by the caller
  uint64_t rebuilds = 0;          // fresh computations of the boundaries (see maybe_rebuild)
}; 

// Cycles of the tracked bars, recorded at the end of every step in which they changed.
struct Snapshots {
  std::vector<uint32_t> bar;
  std::vector<int32_t> step;
  std::vector<uint32_t> n_simplices;
  std::vector<int8_t> dim;
  std::vector<uint32_t> vertices;  // dim + 1 vertices per simplex, snapshot after snapshot
};

inline std::string mebibytes(uint64_t bytes) {
  const uint64_t tenths = (bytes * 10 + (1 << 19)) >> 20;
  return std::to_string(tenths / 10) + "." + std::to_string(tenths % 10);
}

class ZigzagEngine {
  static constexpr uint32_t PENDING = NONE - 1;  // bar born in the current transition

 public:
  // Bars are reported in dimensions 0..max_dim; simplices up to max_dim + 1 are accepted.
  ZigzagEngine(int max_dim, uint64_t max_bytes) : max_dim_(max_dim), top_dim_(max_dim + 1),
                                                  max_bytes_(max_bytes) {
    if (max_dim < 0 || top_dim_ > MAX_DIM)
      throw std::invalid_argument("max_dim must be between 0 and " + std::to_string(MAX_DIM - 1));
  }

  // Records the events that change the class of a bar's cycle (see events()).
  void record_events(bool on) { record_events_ = on; }

  // (step, receiver, giver) triples: at `step` the cycle of bar `receiver` received the cycle of
  // bar `giver`, a change of basis compatible with the right filtration that changes the class of
  // the receiver. Representatives that follow the bars (see the Python package) rewrite the history
  // of the receiver with that of the giver on the steps before `step` where both are alive, so only
  // the events between bars born before `step` are recorded.
  [[nodiscard]] std::vector<int32_t>& events() { return events_; }

  // Bars whose cycles are recorded (ids as in bars()).
  void track(std::vector<int64_t> ids) {
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    tracked_ = std::move(ids);
  }

  void set_external_bytes(uint64_t bytes) { external_bytes_ = bytes; }

  // Work of the reductions between two rebuilds, in multiples of the cost of a rebuild (see
  // maybe_rebuild); 0 rebuilds at every step (for tests).
  void set_rebuild_ratio(uint64_t ratio) { rebuild_ratio_ = ratio; }

  [[nodiscard]] int top_dim() const { return top_dim_; }

  // Records a top-dimensional simplex that the caller left out instead of inserting it.
  void skip_certified() { ++stats_.certified; }

  [[nodiscard]] bool contains(const uint32_t* v, int dim) const {
    return store_.find(v, dim) != NONE;
  }

  // Inserts the simplex with sorted vertices v[0..dim], present from `step` to `last`.
  void insert(const uint32_t* v, int dim, int32_t last, int32_t step) {
    const uint32_t slot = add_simplex(v, dim, last, step);
    const uint64_t key = store_.key(slot);
    bd_ = facets_;

    // Express d(s) in the cycle space of dimension dim - 1.
    cycles_used_.clear();
    boundaries_used_.clear();
    uint64_t max_chain_low = 0;
    while (!bd_.empty()) {
      const uint32_t c = ez_[dim - 1].find(bd_.back());
      if (c == NONE) throw std::logic_error("zzrips: boundary outside the cycle space");
      work_ += bd_.size() + cols_[c].e.size();
      symdiff(bd_, cols_[c].e, tmp_);
      bd_.swap(tmp_);
      ++stats_.column_additions;
      if (cols_[c].kind == Kind::Cycle) {
        cycles_used_.push_back(c);
      } else {
        boundaries_used_.push_back(c);
        max_chain_low = std::max(max_chain_low, low(cols_[c].partner));
      }
    }
    const bool top = dim == top_dim_;
    // A top-dimensional simplex that creates a cycle in which it leaves first is never needed:
    // the rest of that cycle stays until it leaves, so its boundary bounds all along, and it never
    // enters a chain. It is forgotten (cycles of the top dimension are not reported).
    if (top && cycles_used_.empty() && key > max_chain_low) {
      forget_last_insert(slot, last);
      return;
    }
    if (!cycles_used_.empty()) {
      // s kills the youngest class among those that sum to [d(s)]. Its cycle has coefficient 1 in
      // d(s) = sum of the cycles used + boundaries, so the basis swaps it for d(s) itself: a short
      // boundary whose chain is s alone.
      uint32_t y = cycles_used_[0];
      for (uint32_t c : cycles_used_)
        if (cols_[c].order > cols_[y].order) y = c;
      unpivot_cycle_space(y);
      if (record_events_)  // the class that dies is the sum of the classes used
        for (uint32_t c : cycles_used_)
          if (c != y) record_event(step, y, c);
      end_bar(y, step);
      free_column(y);
      const uint32_t b = alloc(dim - 1, Kind::Boundary);
      set_entries(b, facets_);
      const uint32_t chain = alloc(dim, Kind::Chain);
      w_.assign(1, key);
      set_entries(chain, w_);
      cols_[chain].partner = b;
      cols_[b].partner = chain;
      file_chain(chain);
      settle_cycle_space(dim - 1, b);
    } else {  // s creates a cycle: s + (chains of the boundaries used)
      sum_chains();
      w_.insert(std::lower_bound(w_.begin(), w_.end(), key), key);
      if (top && w_.back() == key) {
        forget_last_insert(slot, last);
        return;
      }
      const uint32_t z = alloc(dim, Kind::Cycle);
      set_entries(z, w_);
      cols_[z].order = ++top_;
      if (dim <= max_dim_) new_bar(z);
      settle_cycle_space(dim, z);
    }
    if ((++ops_ & 0xffff) == 0) check_budget();
  }

  // Inserts sigma (sorted vertices sv[0..p]) and its coface tau (tv[0..p+1]) when every other
  // facet of tau is present: sigma is a free face of tau, so the homology does not change. Inserted
  // one after the other, sigma would create a cycle (its boundary bounds the other facets of tau)
  // with the top order, and tau would kill that very cycle, the youngest of the expansion of
  // d(tau), and enter the basis as the boundary d(tau) with chain tau. That is the result here,
  // without the cycle: an elementary expansion costs one settling.
  void insert_pair(const uint32_t* sv, int p, int32_t slast, const uint32_t* tv, int32_t tlast,
                   int32_t step) {
    if (p + 1 > top_dim_) throw std::invalid_argument("the coface is above max_dim + 1");
    add_simplex(sv, p, slast, step);
    const uint32_t slot = add_simplex(tv, p + 1, tlast, step);
    const uint32_t b = alloc(p, Kind::Boundary);
    set_entries(b, facets_);
    const uint32_t chain = alloc(p + 1, Kind::Chain);
    w_.assign(1, store_.key(slot));
    set_entries(chain, w_);
    cols_[chain].partner = b;
    cols_[b].partner = chain;
    file_chain(chain);
    settle_cycle_space(p, b);
    ++stats_.pairs;
    if ((++ops_ & 0xffff) == 0) check_budget();
  }

  // Transition into `step`: removes the simplices whose last step is step - 1.
  void remove_expiring(int32_t step) {
    const int64_t last = static_cast<int64_t>(step) - 1;
    if (last < 0 || static_cast<size_t>(last) >= buckets_.size()) return;
    std::vector<uint32_t> bucket;
    bucket.swap(buckets_[last]);
    std::sort(bucket.begin(), bucket.end(),
              [this](uint32_t a, uint32_t b) { return store_.key(a) > store_.key(b); });
    for (uint32_t slot : bucket) {
      remove_one(slot, step);
      if ((++ops_ & 0xffff) == 0) check_budget();
    }
  }

  // End of the transition into `step`: the bars born in it that are still alive get their ids,
  // snapshots of the tracked cycles, memory check.
  void end_step(int32_t step) {
    step_ = step;
    maybe_rebuild();
    for (uint32_t c : born_) {
      if (cols_[c].bar != PENDING) continue;  // died in the step, or already numbered
      const auto id = static_cast<uint32_t>(bars_.size());
      if (id == PENDING) throw std::length_error("too many bars");
      bars_.push_back({cols_[c].dim, step, -1});
      bar_col_.push_back(c);
      cols_[c].bar = id;
      if (std::binary_search(tracked_.begin(), tracked_.end(), static_cast<int64_t>(id))) {
        tracked_alive_.push_back(id);
        cols_[c].dirty = true;
      }
    }
    born_.clear();
    size_t kept = 0;
    for (uint32_t id : tracked_alive_) {
      const uint32_t c = bar_col_[id];
      if (c == NONE) continue;
      if (cols_[c].dirty) snapshot(id, step, c);
      tracked_alive_[kept++] = id;
    }
    tracked_alive_.resize(kept);
    check_budget();
  }

  void finish(int32_t n_steps) {
    for (Bar& b : bars_)
      if (b.death < 0) b.death = n_steps;
  }

  // The bars alive on at least one step, numbered in the order of their births. A bar born and
  // killed within one transition is alive on no step: it is never numbered nor stored, which keeps
  // the memory proportional to the live complex (such bars outnumber the others by orders of
  // magnitude in dense Rips zigzags).
  [[nodiscard]] const std::vector<Bar>& bars() const { return bars_; }
  [[nodiscard]] const EngineStats& stats() const { return stats_; }
  [[nodiscard]] Snapshots& snapshots() { return snapshots_; }

  [[nodiscard]] uint64_t bytes() const {
    uint64_t total = entry_capacity_ * sizeof(uint64_t) + cols_.capacity() * sizeof(Column) +
                     store_.bytes() + external_bytes_ + bars_.capacity() * sizeof(Bar) +
                     (bar_col_.capacity() + born_.capacity()) * sizeof(uint32_t) +
                     store_.size() * sizeof(uint32_t) +
                     (bd_.capacity() + tmp_.capacity() + w_.capacity() + scratch_.capacity()) *
                         sizeof(uint64_t) +
                     snapshots_.vertices.capacity() * sizeof(uint32_t) +
                     events_.capacity() * sizeof(int32_t);
    for (int d = 0; d <= top_dim_; ++d) total += ez_[d].bytes() + chains_[d].bytes();
    return total;
  }

  void check_budget() {
    const uint64_t b = bytes();
    stats_.peak_bytes = std::max(stats_.peak_bytes, b);
    if (b > max_bytes_)
      throw BudgetExceeded("the zigzag needs more than the " + mebibytes(max_bytes_) +
                           " MiB allowed (" + std::to_string(store_.size()) +
                           " live simplices); use a smaller scale or a lower homology dimension");
  }

 private:
  enum class Kind : uint8_t { Free, Cycle, Boundary, Chain };

  struct Column {
    std::vector<uint64_t> e;  // keys in increasing order; the lowest entry is the last one
    int64_t order = 0;        // Cycle columns
    uint32_t partner = NONE;  // Boundary: its chain; Chain: its boundary
    uint32_t bar = NONE;      // Cycle columns of a reported dimension: id, or PENDING in its birth
                              // transition
    uint64_t filed = 0;        // Chain columns: the lowest entry they are filed under
    uint32_t prev = NONE;      // Chain columns filed under the same lowest entry
    uint32_t next = NONE;
    int8_t dim = 0;
    Kind kind = Kind::Free;
    bool pivoted = false;  // Cycle and Boundary columns: registered in the echelon form
    bool dirty = false;
  };

  static void symdiff(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b,
                      std::vector<uint64_t>& out) {
    out.clear();
    out.reserve(a.size() + b.size());
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
      if (a[i] < b[j]) {
        out.push_back(a[i++]);
      } else if (b[j] < a[i]) {
        out.push_back(b[j++]);
      } else {
        ++i;
        ++j;
      }
    }
    out.insert(out.end(), a.begin() + i, a.end());
    out.insert(out.end(), b.begin() + j, b.end());
  }

  void set_entries(uint32_t c, const std::vector<uint64_t>& v) {
    auto& e = cols_[c].e;
    const uint64_t before = e.capacity();
    if (v.size() > e.capacity() || e.capacity() > 2 * v.size() + 8) {
      std::vector<uint64_t> fresh(v.begin(), v.end());
      e.swap(fresh);
    } else {
      e.assign(v.begin(), v.end());
    }
    entry_capacity_ += e.capacity();
    entry_capacity_ -= before;
    cols_[c].dirty = true;
    stats_.max_column = std::max<uint64_t>(stats_.max_column, e.size());
  }

  // cols_[x] += cols_[y] (entries only).
  void xor_column(uint32_t x, uint32_t y) {
    work_ += cols_[x].e.size() + cols_[y].e.size();
    symdiff(cols_[x].e, cols_[y].e, scratch_);
    set_entries(x, scratch_);
    ++stats_.column_additions;
    if (cols_[x].e.empty()) throw std::logic_error("zzrips: a basis column vanished");
  }

  // x += y for cycle-space columns, keeping each boundary equal to the boundary of its chain.
  void add_column(uint32_t x, uint32_t y) {
    xor_column(x, y);
    if (cols_[x].kind == Kind::Boundary && cols_[y].kind == Kind::Boundary)
      add_to_chain(cols_[x].partner, cols_[y].partner);
  }

  // chain c += column y (another chain, or a cycle), filed again under its new lowest entry.
  void add_to_chain(uint32_t c, uint32_t y) {
    unfile_chain(c);
    xor_column(c, y);
    file_chain(c);
  }

  void file_chain(uint32_t c) {
    const int p = cols_[c].dim;
    const uint64_t l = low(c);
    const uint32_t head = chains_[p].find(l);
    cols_[c].filed = l;
    cols_[c].prev = NONE;
    cols_[c].next = head;
    if (head == NONE) {
      chains_[p].insert(l, c);
    } else {
      cols_[head].prev = c;
      chains_[p].assign(l, c);
    }
  }

  void unfile_chain(uint32_t c) {
    Column& col = cols_[c];
    const int p = col.dim;
    if (col.prev != NONE)
      cols_[col.prev].next = col.next;
    else if (col.next != NONE)
      chains_[p].assign(col.filed, col.next);
    else
      chains_[p].erase(col.filed);
    if (col.next != NONE) cols_[col.next].prev = col.prev;
    col.prev = col.next = NONE;
  }

  uint64_t low(uint32_t c) const { return cols_[c].e.back(); }

  // Validates a simplex, files it, and leaves the keys of its facets in facets_.
  uint32_t add_simplex(const uint32_t* v, int dim, int32_t last, int32_t step) {
    step_ = step;
    if (dim < 0 || dim > top_dim_)
      throw std::invalid_argument("simplex of dimension " + std::to_string(dim) +
                                  " above max_dim + 1");
    if (last < step || last > MAX_STEP) throw std::invalid_argument("invalid last step");
    for (int i = 0; i < dim; ++i)
      if (v[i] >= v[i + 1]) throw std::invalid_argument("simplex vertices must be increasing");
    if (store_.find(v, dim) != NONE)
      throw std::invalid_argument("a simplex is inserted while it is present");
    facets_.clear();
    if (dim > 0) {
      uint32_t face[MAX_VERTICES];
      for (int skip = 0; skip <= dim; ++skip) {
        for (int i = 0, j = 0; i <= dim; ++i)
          if (i != skip) face[j++] = v[i];
        const uint32_t s = store_.find(face, dim - 1);
        if (s == NONE) throw std::invalid_argument("a simplex is inserted before its faces");
        if (store_[s].last < last)
          throw std::invalid_argument("a face leaves before its coface");
        facets_.push_back(store_.key(s));
      }
      std::sort(facets_.begin(), facets_.end());
    }
    const uint32_t slot = store_.add(v, dim, last);
    if (buckets_.size() <= static_cast<size_t>(last)) buckets_.resize(last + 1);
    buckets_[last].push_back(slot);
    ++stats_.inserted;
    stats_.max_live = std::max<uint64_t>(stats_.max_live, store_.size());
    return slot;
  }

  // w_ = sum of the chains of boundaries_used_.
  void sum_chains() {
    w_.clear();
    for (uint32_t b : boundaries_used_) work_ += cols_[cols_[b].partner].e.size();
    if (boundaries_used_.size() <= 4) {
      for (uint32_t b : boundaries_used_) {
        const auto& chain = cols_[cols_[b].partner].e;
        symdiff(w_, chain, tmp_);
        w_.swap(tmp_);
      }
      return;
    }
    tmp_.clear();
    for (uint32_t b : boundaries_used_) {
      const auto& chain = cols_[cols_[b].partner].e;
      tmp_.insert(tmp_.end(), chain.begin(), chain.end());
    }
    std::sort(tmp_.begin(), tmp_.end());
    for (size_t i = 0; i < tmp_.size();) {
      size_t j = i;
      while (j < tmp_.size() && tmp_[j] == tmp_[i]) ++j;
      if ((j - i) % 2 == 1) w_.push_back(tmp_[i]);
      i = j;
    }
  }

  void forget_last_insert(uint32_t slot, int32_t last) {
    buckets_[last].pop_back();
    store_.remove(slot);
    --stats_.inserted;
    ++stats_.forgotten;
  }

  uint32_t alloc(int dim, Kind kind) {
    uint32_t c;
    if (!free_cols_.empty()) {
      c = free_cols_.back();
      free_cols_.pop_back();
    } else {
      c = static_cast<uint32_t>(cols_.size());
      cols_.emplace_back();
    }
    Column& col = cols_[c];
    col.dim = static_cast<int8_t>(dim);
    col.kind = kind;
    col.order = 0;
    col.partner = NONE;
    col.bar = NONE;
    col.prev = col.next = NONE;
    col.pivoted = false;
    col.dirty = false;
    return c;
  }

  void free_column(uint32_t c) {
    Column& col = cols_[c];
    entry_capacity_ -= col.e.capacity();
    std::vector<uint64_t>().swap(col.e);
    col.kind = Kind::Free;
    col.pivoted = false;
    free_cols_.push_back(c);
  }

  void unpivot_cycle_space(uint32_t c) {
    if (cols_[c].pivoted) {
      ez_[cols_[c].dim].erase(low(c));
      cols_[c].pivoted = false;
    }
  }

  // Registers a Cycle or Boundary column, adding columns until its lowest entry is free. A column
  // may only receive a column of lower order: Boundary columns are the lowest, and of two
  // boundaries the one whose chain has the lower lowest entry is added to the other, which mostly
  // keeps the lowest entries of the chains (they are filed again when they change).
  void settle_cycle_space(int p, uint32_t x) {
    while (true) {
      const uint64_t l = low(x);
      const uint32_t w = ez_[p].find(l);
      if (w == NONE) {
        ez_[p].insert(l, x);
        cols_[x].pivoted = true;
        return;
      }
      const Kind kx = cols_[x].kind, kw = cols_[w].kind;
      bool x_receives;
      if (kx == Kind::Cycle && kw == Kind::Cycle)
        x_receives = cols_[w].order < cols_[x].order;
      else if (kx == Kind::Cycle)
        x_receives = true;
      else if (kw == Kind::Cycle)
        x_receives = false;
      else
        x_receives = low(cols_[w].partner) < low(cols_[x].partner);
      if (x_receives) {
        if (record_events_ && kx == Kind::Cycle && kw == Kind::Cycle) record_event(step_, x, w);
        add_column(x, w);
      } else {
        if (record_events_ && kx == Kind::Cycle && kw == Kind::Cycle) record_event(step_, w, x);
        ez_[p].assign(l, x);
        cols_[x].pivoted = true;
        cols_[w].pivoted = false;
        add_column(w, x);
        x = w;
      }
    }
  }

  // Amortized rebuild: the boundaries are computed afresh when the work of the reductions since the
  // last rebuild reaches rebuild_ratio_ times the estimated cost of a rebuild, so rebuilds take a
  // bounded share of the time, and happen often only when the reductions become expensive. The
  // rule only depends on the operations, so that the two passes of the representatives agree.
  static constexpr uint64_t REBUILD_OVERHEAD = 32;  // per simplex: lookups of the facets etc.

  void maybe_rebuild() {
    const uint64_t estimate = store_.size() * (rebuild_cost_ + REBUILD_OVERHEAD);
    if (work_ - work_at_rebuild_ < rebuild_ratio_ * estimate) return;
    const uint64_t before = work_;
    rebuild();
    if (store_.size() > 0) rebuild_cost_ = (work_ - before) / store_.size();
    work_at_rebuild_ = work_;
    ++stats_.rebuilds;
  }

  // Replaces the Boundary and Chain columns by those of a fresh reduction of the current complex,
  // then settles the Cycle columns among them. Cycle and Boundary columns still span the cycles,
  // the boundaries are still those of their chains, and Cycle columns only receive boundaries or
  // Cycle columns of lower order (recorded as usual), so bars and their classes are unchanged.
  void rebuild() {
    std::vector<uint32_t> cycles;
    for (uint32_t c = 0; c < cols_.size(); ++c) {
      Column& col = cols_[c];
      if (col.kind == Kind::Cycle) {
        col.pivoted = false;
        cycles.push_back(c);
      } else if (col.kind != Kind::Free) {
        col.prev = col.next = NONE;
        free_column(c);
      }
    }
    for (int d = 0; d <= top_dim_; ++d) {
      ez_[d].clear();
      chains_[d].clear();
    }
    // Simplices in order of dimension, then of insertion, as a fresh stream would bring them.
    std::vector<std::pair<uint64_t, uint32_t>> order;
    order.reserve(store_.size());
    for (const auto& bucket : buckets_)
      for (uint32_t slot : bucket) {
        const SimplexRecord& r = store_[slot];
        if (r.dim > 0)
          order.emplace_back((static_cast<uint64_t>(r.dim) << 40) | (r.key & (MAX_INSERTIONS - 1)),
                             slot);
      }
    std::sort(order.begin(), order.end());
    for (const auto& [rank, slot] : order) {
      const SimplexRecord& r = store_[slot];
      const uint64_t key = r.key;
      const int dim = r.dim;
      facet_keys(r);
      bd_ = facets_;
      boundaries_used_.clear();
      while (!bd_.empty()) {
        const uint32_t c = ez_[dim - 1].find(bd_.back());
        if (c == NONE) break;
        work_ += bd_.size() + cols_[c].e.size();
        symdiff(bd_, cols_[c].e, tmp_);
        bd_.swap(tmp_);
        boundaries_used_.push_back(c);
      }
      if (bd_.empty()) continue;  // a cycle: the Cycle columns and boundaries already span them
      sum_chains();
      w_.insert(std::lower_bound(w_.begin(), w_.end(), key), key);
      const uint32_t b = alloc(dim - 1, Kind::Boundary);
      set_entries(b, bd_);
      const uint32_t chain = alloc(dim, Kind::Chain);
      set_entries(chain, w_);
      cols_[chain].partner = b;
      cols_[b].partner = chain;
      file_chain(chain);
      ez_[dim - 1].insert(low(b), b);
      cols_[b].pivoted = true;
    }
    std::sort(cycles.begin(), cycles.end(),
              [this](uint32_t a, uint32_t b) { return cols_[a].order < cols_[b].order; });
    for (uint32_t c : cycles) settle_cycle_space(cols_[c].dim, c);
  }

  // facets_ = keys of the facets of a live simplex, increasing.
  void facet_keys(const SimplexRecord& r) {
    facets_.clear();
    uint32_t face[MAX_VERTICES];
    for (int skip = 0; skip <= r.dim; ++skip) {
      for (int i = 0, j = 0; i <= r.dim; ++i)
        if (i != skip) face[j++] = r.v[i];
      facets_.push_back(store_.key(store_.find(face, r.dim - 1)));
    }
    std::sort(facets_.begin(), facets_.end());
  }

  void remove_one(uint32_t slot, int32_t step) {
    step_ = step;
    const int dim = store_[slot].dim;
    const uint64_t key = store_.key(slot);
    holding_.clear();  // the chains that contain s
    for (uint32_t c = chains_[dim].find(key); c != NONE; c = cols_[c].next) holding_.push_back(c);
    const uint32_t z = ez_[dim].find(key);
    if (z != NONE) {  // s is on a cycle: take it out of the chains with that cycle, the bar dies
      if (cols_[z].kind != Kind::Cycle)
        throw std::logic_error("zzrips: a removed simplex has a coface");
      for (uint32_t c : holding_) add_to_chain(c, z);
      ez_[dim].erase(key);
      cols_[z].pivoted = false;
      end_bar(z, step);
      free_column(z);
    } else if (!holding_.empty()) {  // the boundary of a chain stops bounding: backward birth
      uint32_t c0 = holding_[0];
      for (uint32_t c : holding_)
        if (cols_[c].e.size() < cols_[c0].e.size()) c0 = c;
      const uint32_t b0 = cols_[c0].partner;
      moved_.clear();
      for (uint32_t c : holding_) {
        if (c == c0) continue;
        add_to_chain(c, c0);
        const uint32_t b = cols_[c].partner;
        unpivot_cycle_space(b);
        xor_column(b, b0);
        moved_.push_back(b);
      }
      unfile_chain(c0);
      free_column(c0);
      cols_[b0].kind = Kind::Cycle;
      cols_[b0].partner = NONE;
      cols_[b0].order = --bottom_;
      new_bar(b0);
      for (uint32_t b : moved_) settle_cycle_space(dim - 1, b);
    } else {
      throw std::logic_error("zzrips: a removed simplex is in no column");
    }
    store_.remove(slot);
    ++stats_.removed;
  }

  // The cycle of a reported bar received the cycle of another (of lower order) at `step`. Bars born
  // at `step` have no id yet and need no event (see events()).
  void record_event(int32_t step, uint32_t receiver, uint32_t giver) {
    const uint32_t r = cols_[receiver].bar, g = cols_[giver].bar;
    if (r == NONE || r == PENDING || g == NONE || g == PENDING) return;
    events_.push_back(step);
    events_.push_back(static_cast<int32_t>(cols_[receiver].bar));
    events_.push_back(static_cast<int32_t>(cols_[giver].bar));
  }

  // A bar is born in the current transition; it is numbered at the end of it (see bars()).
  void new_bar(uint32_t c) {
    cols_[c].bar = PENDING;
    born_.push_back(c);
  }

  void end_bar(uint32_t c, int32_t step) {
    const uint32_t id = cols_[c].bar;
    cols_[c].bar = NONE;
    if (id == NONE || id == PENDING) return;
    bars_[id].death = step;
    bar_col_[id] = NONE;
  }

  void snapshot(uint32_t id, int32_t step, uint32_t c) {
    Column& col = cols_[c];
    snapshots_.bar.push_back(id);
    snapshots_.step.push_back(step);
    snapshots_.n_simplices.push_back(static_cast<uint32_t>(col.e.size()));
    snapshots_.dim.push_back(col.dim);
    for (uint64_t key : col.e) {
      const SimplexRecord& r = store_[store_.slot_of(key)];
      snapshots_.vertices.insert(snapshots_.vertices.end(), r.v.begin(), r.v.begin() + r.dim + 1);
    }
    col.dirty = false;
  }

  int max_dim_;
  int top_dim_;
  uint64_t max_bytes_;
  uint64_t external_bytes_ = 0;
  uint64_t ops_ = 0;
  uint64_t work_ = 0;              // entries visited by the reductions (see maybe_rebuild)
  uint64_t work_at_rebuild_ = 0;
  uint64_t rebuild_cost_ = 16;     // entries visited per simplex by the last rebuild
  uint64_t rebuild_ratio_ = 4;
  int32_t step_ = 0;
  bool record_events_ = false;
  std::vector<int32_t> events_;
  uint64_t entry_capacity_ = 0;
  int64_t top_ = 0;
  int64_t bottom_ = 0;

  SimplexStore store_;
  std::vector<std::vector<uint32_t>> buckets_;  // live simplices by last step
  std::vector<Column> cols_;
  std::vector<uint32_t> free_cols_;
  std::array<KeyMap, MAX_DIM + 1> ez_;  // cycle space: lowest entry -> Cycle/Boundary column
  std::array<KeyMap, MAX_DIM + 1> chains_;  // lowest entry -> first chain filed under it

  std::vector<Bar> bars_;
  std::vector<uint32_t> bar_col_;
  std::vector<uint32_t> born_;  // columns of the bars born in the current transition
  std::vector<int64_t> tracked_;
  std::vector<uint32_t> tracked_alive_;
  Snapshots snapshots_;
  EngineStats stats_;

  std::vector<uint64_t> bd_, facets_, tmp_, w_, scratch_;
  std::vector<uint32_t> cycles_used_, boundaries_used_, holding_, moved_;
};

}  // namespace zzrips
