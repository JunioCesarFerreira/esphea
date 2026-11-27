// Python bindings of the zzrips core.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "engine.hpp"
#include "filtration.hpp"
#include "rips.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

template <class T>
nb::ndarray<nb::numpy, T, nb::ndim<1>> to_numpy(std::vector<T>&& values) {
  auto* owned = new std::vector<T>(std::move(values));
  nb::capsule owner(owned, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
  return nb::ndarray<nb::numpy, T, nb::ndim<1>>(owned->data(), {owned->size()}, owner);
}

// Calls `callback(step, n_steps)` (with the GIL) after every step; a true result stops the run.
std::function<void(int32_t)> step_callback(nb::object callback, int32_t n_steps) {
  if (callback.is_none()) return [](int32_t) {};
  return [callback, n_steps](int32_t step) {
    nb::gil_scoped_acquire gil;
    nb::object stop = callback(step, n_steps);
    if (!stop.is_none() && nb::cast<bool>(stop))
      throw zzrips::Interrupted("the zigzag computation was asked to stop");
  };
}

nb::dict result(zzrips::ZigzagEngine& engine, const zzrips::RipsStats* rips) {
  const auto& bars = engine.bars();
  std::vector<int32_t> dim(bars.size()), birth(bars.size()), death(bars.size());
  for (size_t i = 0; i < bars.size(); ++i) {
    dim[i] = bars[i].dim;
    birth[i] = bars[i].birth;
    death[i] = bars[i].death;
  }
  zzrips::Snapshots& s = engine.snapshots();
  const zzrips::EngineStats& st = engine.stats();
  nb::dict stats;
  stats["simplices"] = st.inserted;
  stats["max_live_simplices"] = st.max_live;
  stats["column_additions"] = st.column_additions;
  stats["peak_bytes"] = st.peak_bytes;
  stats["max_column"] = st.max_column;
  stats["pairs"] = st.pairs;
  stats["forgotten"] = st.forgotten;
  stats["certified"] = st.certified;
  stats["rebuilds"] = st.rebuilds;
  if (rips != nullptr) {
    stats["edges"] = rips->edges;
    stats["max_live_points"] = rips->max_live_points;
  }
  nb::dict out;
  out["dim"] = to_numpy(std::move(dim));
  out["birth"] = to_numpy(std::move(birth));
  out["death"] = to_numpy(std::move(death));
  out["snapshot_bar"] = to_numpy(std::move(s.bar));
  out["snapshot_step"] = to_numpy(std::move(s.step));
  out["snapshot_size"] = to_numpy(std::move(s.n_simplices));
  out["snapshot_dim"] = to_numpy(std::move(s.dim));
  out["snapshot_vertices"] = to_numpy(std::move(s.vertices));
  out["events"] = to_numpy(std::move(engine.events()));
  out["stats"] = stats;
  return out;
}

using Points = nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Steps = nb::ndarray<const int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using VertexArray = nb::ndarray<const uint32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using SizeArray = nb::ndarray<const uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

nb::dict rips_zigzag(Points points, Steps first, Steps last, int32_t n_steps, double epsilon,
                     int max_dim, uint64_t max_bytes, std::vector<int64_t> track,
                     bool events, nb::object callback, bool shortcuts, uint64_t rebuild_ratio) {
  const size_t n = points.shape(0);
  if (first.shape(0) != n || last.shape(0) != n)
    throw std::invalid_argument("points, first and last must have the same length");
  zzrips::ZigzagEngine engine(max_dim, max_bytes);
  engine.track(std::move(track));
  engine.record_events(events);
  engine.set_rebuild_ratio(rebuild_ratio);
  auto on_step = step_callback(callback, n_steps);
  zzrips::RipsStream stream(points.data(), n, points.shape(1), first.data(), last.data(), n_steps,
                            epsilon, max_dim + 1, shortcuts);
  {
    nb::gil_scoped_release release;
    stream.run(engine, on_step);
  }
  return result(engine, &stream.stats());
}

nb::dict filtration_zigzag(VertexArray vertices, SizeArray sizes, Steps first, Steps last,
                           int32_t n_steps, int max_dim, uint64_t max_bytes,
                           std::vector<int64_t> track, bool events, nb::object callback,
                           uint64_t rebuild_ratio) {
  const size_t n = sizes.shape(0);
  if (first.shape(0) != n || last.shape(0) != n)
    throw std::invalid_argument("sizes, first and last must have the same length");
  uint64_t total = 0;
  for (size_t i = 0; i < n; ++i) total += sizes.data()[i];
  if (total != vertices.shape(0))
    throw std::invalid_argument("the sizes do not add up to the number of vertices");
  zzrips::ZigzagEngine engine(max_dim, max_bytes);
  engine.track(std::move(track));
  engine.record_events(events);
  engine.set_rebuild_ratio(rebuild_ratio);
  auto on_step = step_callback(callback, n_steps);
  {
    nb::gil_scoped_release release;
    zzrips::run_filtration(vertices.data(), sizes.data(), n, first.data(), last.data(), n_steps,
                           engine, on_step);
  }
  return result(engine, nullptr);
}

}  // namespace

NB_MODULE(_core, m) {
  m.doc() = "zzrips core: streaming zigzag persistence over Z/2";
  m.attr("MAX_DIMENSION") = zzrips::MAX_DIM - 1;
  m.attr("MAX_STEPS") = zzrips::MAX_STEP;
  nb::exception<zzrips::BudgetExceeded>(m, "MemoryBudgetExceededError", PyExc_MemoryError);
  nb::register_exception_translator([](const std::exception_ptr& p, void*) {
    try {
      std::rethrow_exception(p);
    } catch (const zzrips::Interrupted& e) {
      PyErr_SetString(PyExc_InterruptedError, e.what());
    }
  });
  m.def("rips_zigzag", &rips_zigzag, "points"_a, "first"_a, "last"_a, "n_steps"_a, "epsilon"_a,
        "max_dim"_a, "max_bytes"_a, "track"_a, "events"_a, "callback"_a.none(), "shortcuts"_a = true,
        "rebuild_ratio"_a = 4);
  m.def("filtration_zigzag", &filtration_zigzag, "vertices"_a, "sizes"_a, "first"_a, "last"_a,
        "n_steps"_a, "max_dim"_a, "max_bytes"_a, "track"_a, "events"_a, "callback"_a.none(),
        "rebuild_ratio"_a = 4);
}
