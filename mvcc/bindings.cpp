#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <chrono>

#include "mvcc_hnsw.h"

namespace py = pybind11;
using mvcc::Index;

class PyIndex
{
 public:
  PyIndex(const std::string &space, int dim) : dim_(dim)
  {
    if (space != "l2") throw std::runtime_error("only l2 (normalise for cosine)");
  }

  void init_index(size_t max_elements, size_t M, size_t ef_construction, size_t min_block, size_t scan_max)
  {
    ix_.reset(new Index(dim_, max_elements, M, ef_construction, min_block, scan_max));
  }

  // scalars = timestamps, non-decreasing across calls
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
    ix_->Delete(ids.data(), ids.size());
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

  // Q (nq x dim), ranges (nq x 2) -> (ids nq x k, -1 padded; seconds spent searching, timed in C++)
  py::tuple batch_query(py::array_t<float, py::array::c_style | py::array::forcecast> Q,
                        py::array_t<int64_t, py::array::c_style | py::array::forcecast> ranges, size_t k)
  {
    auto q = Q.request();
    size_t nq = q.shape[0];
    py::array_t<int64_t> I({nq, k});
    std::fill(I.mutable_data(), I.mutable_data() + nq * k, -1);
    const float *qp = (const float *)q.ptr; const int64_t *rp = ranges.data(); int64_t *ip = I.mutable_data();
    double secs = 0;
    {
      py::gil_scoped_release rel;
      std::vector<std::pair<float, size_t>> out;
      for (size_t i = 0; i < nq; i++)
      {
        auto t0 = std::chrono::steady_clock::now();
        ix_->Search(qp + i * dim_, rp[2 * i], rp[2 * i + 1], k, out);
        secs += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        for (size_t j = 0; j < out.size(); j++) ip[i * k + j] = (int64_t)out[j].second;
      }
    }
    return py::make_tuple(I, secs);
  }

  // Layer `layer` of block (level, block) as of local version `version` (-1 = now):
  // (offsets[n+1], neighbours sorted per node). For the snapshot-exactness test.
  py::tuple dump_graph(size_t level, size_t block, int layer, long version) const
  {
    const mvcc::VGraph &g = ix_->graph(level, block);
    mvcc::idt v = version < 0 ? mvcc::kNow : (mvcc::idt)version;
    size_t n = version < 0 ? g.size() : std::min<size_t>(g.size(), (size_t)version + 1);
    std::vector<int64_t> off(n + 1, 0);
    std::vector<uint32_t> all;
    std::vector<mvcc::idt> nb;
    for (size_t u = 0; u < n; u++)
    {
      g.NeighborsAt((mvcc::idt)u, layer, v, nb);
      all.insert(all.end(), nb.begin(), nb.end());
      off[u + 1] = (int64_t)all.size();
    }
    return py::make_tuple(py::array_t<int64_t>(off.size(), off.data()), py::array_t<uint32_t>(all.size(), all.data()));
  }
  py::tuple entry_at(size_t level, size_t block, long version) const
  {
    const mvcc::VGraph &g = ix_->graph(level, block);
    mvcc::idt ep; int lv;
    g.EntryAt(version < 0 ? mvcc::kNow : (mvcc::idt)version, ep, lv);
    return py::make_tuple(ep, lv);
  }

  // layer-0 history length of every node of block (level, block)
  py::array_t<uint32_t> hist_lengths(size_t level, size_t block) const
  {
    const mvcc::VGraph &g = ix_->graph(level, block);
    py::array_t<uint32_t> out(g.size());
    for (size_t u = 0; u < g.size(); u++) out.mutable_data()[u] = g.HistLen((mvcc::idt)u);
    return out;
  }
  py::dict hist_counters(bool reset)
  {
    mvcc::HistCounters &c = mvcc::Counters();
    py::dict d; d["slow_nodes"] = c.slow_nodes; d["scanned"] = c.scanned; d["emitted"] = c.emitted;
    if (reset) c = mvcc::HistCounters();
    return d;
  }

  py::dict get_stats() const
  {
    py::dict d;
    size_t links, hist, removed;
    ix_->memory(links, hist, removed);
    auto &s = ix_->stats();
    d["n"] = ix_->size(); d["levels"] = ix_->num_levels();
    py::list bs, nb;
    for (size_t k = 0; k < ix_->num_levels(); k++) bs.append(ix_->block_size(k)), nb.append(ix_->num_blocks(k));
    d["block_sizes"] = bs; d["blocks"] = nb;
    d["link_bytes"] = links; d["hist_bytes"] = hist; d["removed_edges"] = removed;
    d["vector_bytes"] = ix_->size() * (size_t)dim_ * sizeof(float);
    d["queries"] = s.queries; d["graph_searches"] = s.graph_searches; d["scans"] = s.scans;
    d["scanned"] = s.scanned; d["single"] = s.single; d["split"] = s.split; d["hops"] = s.hops;
    return d;
  }
  void reset_stats() { ix_->stats() = Index::Stats(); }

  void set_ef(size_t v) { ix_->set_ef(v); }
  void set_al(size_t) {}               // harness compatibility (HSIG knobs)
  void set_search_strategy(int) {}
  void set_plan(int v) { ix_->set_plan(v); }
  void set_tau(double v) { ix_->set_tau(v); }
  void set_ef_split(bool v) { ix_->set_ef_split(v); }
  void set_scan_max(size_t v) { ix_->set_scan_max(v); }
  void set_num_threads(int t) { threads_ = t; }
  size_t element_count() const { return ix_->live(); }

 private:
  int dim_;
  int threads_ = 1;
  std::unique_ptr<Index> ix_;
};

PYBIND11_MODULE(mvcc_hnsw, m)
{
  py::class_<PyIndex>(m, "HybridIndex", py::module_local())
      .def(py::init<const std::string &, int>(), py::arg("space"), py::arg("dim"))
      .def("init_index", &PyIndex::init_index, py::arg("max_elements"), py::arg("M") = 16,
           py::arg("ef_construction") = 200, py::arg("min_block") = 8192, py::arg("scan_max") = 2048)
      .def("add_items", &PyIndex::add_items)
      .def("delete_items", &PyIndex::delete_items)
      .def("hybrid_query", &PyIndex::hybrid_query)
      .def("batch_query", &PyIndex::batch_query)
      .def("dump_graph", &PyIndex::dump_graph, py::arg("level"), py::arg("block"), py::arg("layer"), py::arg("version") = -1)
      .def("entry_at", &PyIndex::entry_at, py::arg("level"), py::arg("block"), py::arg("version") = -1)
      .def("hist_lengths", &PyIndex::hist_lengths)
      .def("hist_counters", &PyIndex::hist_counters, py::arg("reset") = true)
      .def("get_stats", &PyIndex::get_stats)
      .def("reset_stats", &PyIndex::reset_stats)
      .def("set_ef", &PyIndex::set_ef)
      .def("set_al", &PyIndex::set_al)
      .def("set_search_strategy", &PyIndex::set_search_strategy)
      .def("set_plan", &PyIndex::set_plan)
      .def("set_tau", &PyIndex::set_tau)
      .def("set_ef_split", &PyIndex::set_ef_split)
      .def("set_scan_max", &PyIndex::set_scan_max)
      .def("set_num_threads", &PyIndex::set_num_threads)
      .def_property_readonly("element_count", &PyIndex::element_count);
}
