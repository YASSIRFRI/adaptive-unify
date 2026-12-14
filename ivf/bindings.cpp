#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "ivf_hsig.h"

namespace py = pybind11;
using ivfhsig::CentroidMode;
using ivfhsig::Index;
using ivfhsig::SearchStrategy;

class PyIndex
{
 public:
  PyIndex(const std::string &space, int dim) : dim_(dim)
  {
    if (space != "l2") throw std::runtime_error("only l2 (normalise for cosine)");
  }

  void init_index(py::array_t<int64_t, py::array::c_style | py::array::forcecast> slot_ranges,
                  size_t max_elements,
                  py::array_t<float, py::array::c_style | py::array::forcecast> centroids,
                  size_t M, size_t ef_construction, size_t nprobe_build)
  {
    auto sr = slot_ranges.request();
    auto ce = centroids.request();
    if (sr.ndim != 2 || sr.shape[1] != 2) throw std::runtime_error("slot_ranges must be Bx2");
    // centroids: (B, K, dim) = an IVF per segment, or (K, dim) = one shared codebook
    if (!((ce.ndim == 2 && ce.shape[1] == dim_) || (ce.ndim == 3 && ce.shape[2] == dim_)))
      throw std::runtime_error("centroids must be BxKxdim or Kxdim");
    const CentroidMode mode = ce.ndim == 3 ? CentroidMode::PerSegment : CentroidMode::Shared;
    if (mode == CentroidMode::PerSegment && ce.shape[0] != sr.shape[0])
      throw std::runtime_error("per-segment centroids need one codebook per segment (B x K x dim)");
    size_t K = ce.ndim == 3 ? ce.shape[1] : ce.shape[0];
    std::vector<int64_t> lower(sr.shape[0]);
    for (ssize_t i = 0; i < sr.shape[0]; i++) lower[i] = ((int64_t *)sr.ptr)[2 * i];
    ix_.reset(new Index(dim_, max_elements, lower, (float *)ce.ptr, mode, K, M,
                        ef_construction, nprobe_build));
  }

  void add_items(py::array_t<float, py::array::c_style | py::array::forcecast> data,
                 py::array_t<int64_t, py::array::c_style | py::array::forcecast> scalars,
                 py::array_t<size_t, py::array::c_style | py::array::forcecast> ids)
  {
    auto d = data.request();
    if (d.ndim != 2 || d.shape[1] != dim_) throw std::runtime_error("data must be Nxdim");
    if (scalars.size() != d.shape[0] || ids.size() != d.shape[0])
      throw std::runtime_error("scalars/ids length mismatch");
    const float *dp = (float *)d.ptr; const int64_t *sp = scalars.data(); const size_t *ip = ids.data();
    size_t n = d.shape[0];
    py::gil_scoped_release rel;
    ix_->AddBatch(dp, sp, ip, n, threads_);
  }

  void delete_items(py::array_t<size_t, py::array::c_style | py::array::forcecast> ids)
  {
    const size_t *ip = ids.data(); size_t n = ids.size();
    py::gil_scoped_release rel;
    ix_->Delete(ip, n, threads_);
  }

  py::tuple hybrid_query(py::array_t<float, py::array::c_style | py::array::forcecast> q,
                         py::array_t<int64_t, py::array::c_style | py::array::forcecast> range, size_t k)
  {
    std::vector<std::pair<float, size_t>> out;
    ix_->Search(q.data(), range.data()[0], range.data()[1], k, out);
    py::array_t<size_t> I(out.size());
    py::array_t<float> Dd(out.size());
    for (size_t i = 0; i < out.size(); i++)
    {
      I.mutable_data()[i]  = out[i].second;
      Dd.mutable_data()[i] = out[i].first;
    }
    return py::make_tuple(I, Dd);
  }

  size_t rebalance() { return ix_->Rebalance(threads_); }
  py::tuple count_stale() { auto r = ix_->CountStale(); return py::make_tuple(r.first, r.second); }
  std::vector<size_t> get_slot_counts() const { return ix_->segment_sizes(); }
  std::vector<int64_t> get_bounds() const { return ix_->segment_bounds(); }
  py::list get_rebalance_log() const
  {
    py::list out;
    for (auto &e : ix_->rebalance_log())
    {
      py::dict d; d["n"] = e.live_count; d["moves"] = e.num_moved; d["retrains"] = e.num_retrained; d["seconds"] = e.seconds;
      out.append(d);
    }
    return out;
  }
  void set_ef(size_t v) { ix_->set_ef(v); }
  void set_al(size_t v) { ix_->set_activated_links(v); }
  void set_nprobe(size_t v) { ix_->set_nprobe(v); }
  // Python keeps passing an int: 0 = graph, 1 = IVF scan.
  void set_search_strategy(int v)
  {
    switch (v)
    {
      case 0:
        ix_->set_search_strategy(SearchStrategy::Graph);
        break;
      case 1:
        ix_->set_search_strategy(SearchStrategy::IvfScan);
        break;
      default:
        throw std::runtime_error("search strategy must be 0 (graph) or 1 (IVF scan)");
    }
  }
  void set_auto_balance(double v) { ix_->set_auto_rebalance_ratio(v); }
  void set_repair_nprobe(size_t v) { ix_->set_repair_nprobe(v); }
  void set_num_threads(int t) { threads_ = t; }
  size_t element_count() const { return ix_->live_count(); }

 private:
  int dim_;
  int threads_ = 1;
  std::unique_ptr<Index> ix_;
};

PYBIND11_MODULE(ivf_hsig, m)
{
  py::class_<PyIndex>(m, "HybridIndex", py::module_local())
      .def(py::init<const std::string &, int>(), py::arg("space"), py::arg("dim"))
      .def("init_index", &PyIndex::init_index, py::arg("slot_ranges"), py::arg("max_elements"),
           py::arg("centroids"), py::arg("M") = 16, py::arg("ef_construction") = 200,
           py::arg("nprobe_build") = 16)
      .def("add_items", &PyIndex::add_items)
      .def("delete_items", &PyIndex::delete_items)
      .def("hybrid_query", &PyIndex::hybrid_query)
      .def("rebalance", &PyIndex::rebalance)
      .def("count_stale", &PyIndex::count_stale)
      .def("get_slot_counts", &PyIndex::get_slot_counts)
      .def("get_bounds", &PyIndex::get_bounds)
      .def("get_rebalance_log", &PyIndex::get_rebalance_log)
      .def("set_ef", &PyIndex::set_ef)
      .def("set_al", &PyIndex::set_al)
      .def("set_nprobe", &PyIndex::set_nprobe)
      .def("set_search_strategy", &PyIndex::set_search_strategy)
      .def("set_auto_balance", &PyIndex::set_auto_balance)
      .def("set_repair_nprobe", &PyIndex::set_repair_nprobe)
      .def("set_num_threads", &PyIndex::set_num_threads)
      .def_property_readonly("element_count", &PyIndex::element_count);
}
