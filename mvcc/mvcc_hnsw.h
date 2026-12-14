#pragma once
// MVCC-HNSW: a versioned ("time-travel") HNSW for range queries on an
// attribute that is the insertion order (timestamps).
//
//   * Vectors arrive in non-decreasing timestamp order. The global id of a
//     vector is its arrival rank, so a time window [t1, t2] is a contiguous id
//     range [a, b] (two binary searches on the timestamp array).
//   * VGraph is an ordinary HNSW whose edges are never physically lost. Every
//     edge u->w is created by the insert of max(u, w), so "added <= v" is just
//     "w <= v" and needs no stored stamp. When pruning drops an edge it goes to
//     the node's history log with the version (id of the insert) that removed
//     it. The neighbours of u at version v are therefore
//         { current w : w <= v }  +  { logged (w, removed) : w <= v < removed }
//     which is exactly u's list right after insert v. With the entry-point
//     history this makes a search "as of v" run on the graph that existed then.
//   * Index keeps one VGraph per block and level. Level k cuts the id axis into
//     blocks of min_block * 2^k ids; each vector is inserted into the open
//     block of every level. Inserts into one graph are sequential (snapshots
//     are exact); the levels are built in parallel.
//   * Query [a, b]: at most two graph searches plus exact scans of small ends.
//       right part [m, b]  = prefix of the block that starts at m -> snapshot
//                            search as of b, nothing to filter;
//       left part  [a, m)  = suffix of a closed block of the smallest fitting
//                            size -> filtered search, more than half in range.
//     Results only ever come from ids in [a, b]: inclusion is strict.
//
// Distances come from hannlib's L2Space so QPS is comparable with HSIG.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <queue>
#include <random>
#include <stdexcept>
#include <vector>

#include <omp.h>

#include "hannlib/core/base.h"

namespace mvcc
{
typedef uint32_t idt;
typedef std::pair<float, idt> DI;
static const idt kNow = std::numeric_limits<idt>::max();

struct Hist  // an edge that pruning removed
{
  idt nbr;
  idt removed;  // local id of the insert that removed it
};

struct HistVec  // append-only, ordered by `removed`
{
  Hist *p = nullptr;
  uint32_t n = 0, cap = 0;
  void push(Hist h)
  {
    if (n == cap)
    {
      cap = cap ? cap * 2 : 4;
      p = (Hist *)std::realloc(p, cap * sizeof(Hist));
      if (!p) throw std::bad_alloc();
    }
    p[n++] = h;
  }
};

struct HistCounters  // per-thread: how much history the snapshot reads touched
{
  size_t slow_nodes = 0, scanned = 0, emitted = 0;
};
inline HistCounters &Counters()
{
  static thread_local HistCounters c;
  return c;
}

struct Visited  // per-thread visit stamps
{
  std::vector<uint32_t> tag;
  uint32_t cur = 0;
  void reset(size_t n)
  {
    if (tag.size() < n) tag.assign(n, 0), cur = 0;
    if (++cur == 0) std::fill(tag.begin(), tag.end(), 0), cur = 1;
  }
  bool test_set(idt i)
  {
    if (tag[i] == cur) return true;
    tag[i] = cur;
    return false;
  }
};

// One versioned HNSW over the global ids [base, base + cap). Node ids are local.
class VGraph
{
 public:
  VGraph(const float *vectors, size_t dim, hannlib::DISTFUNC<float> fn, void *param,
         size_t base, size_t cap, size_t M, size_t efc, uint64_t seed)
      : vec_(vectors + base * dim), dim_(dim), fn_(fn), param_(param), base_(base),
        cap_(cap), M_(M), M0_(2 * M), efc_(std::max(efc, M)), mult_(1.0 / std::log((double)M)),
        rng_(seed)
  {
    links0_.assign(cap_ * (M0_ + 1), 0);
    hist0_.resize(cap_);
    upper_.assign(cap_, nullptr);
    uhist_.assign(cap_, nullptr);
    level_.assign(cap_, 0);
  }
  ~VGraph()
  {
    for (size_t i = 0; i < n_; i++)
    {
      std::free(hist0_[i].p);
      if (upper_[i]) std::free(upper_[i]);
      if (uhist_[i])
      {
        for (int l = 0; l < level_[i]; l++) std::free(uhist_[i][l].p);
        delete[] uhist_[i];
      }
    }
  }
  VGraph(const VGraph &) = delete;

  size_t size() const { return n_; }
  size_t base() const { return base_; }
  size_t capacity() const { return cap_; }

  // Insert local id == size(). Not thread-safe: one writer per graph.
  void Insert()
  {
    idt u = (idt)n_;
    if (u >= cap_) throw std::runtime_error("mvcc: block is full");
    const float *q = V(u);
    int lev = (int)(-std::log(std::uniform_real_distribution<double>(1e-12, 1.0)(rng_)) * mult_);
    level_[u] = lev;
    if (lev > 0)
    {
      upper_[u] = (idt *)std::calloc((size_t)lev * (M_ + 1), sizeof(idt));
      uhist_[u] = new HistVec[lev];
    }
    n_++;
    if (u == 0)
    {
      eps_.push_back({0, 0, lev});
      return;
    }
    idt cur = eps_.back().ep;
    int maxl = eps_.back().level;
    float dcur = D(q, cur);
    for (int l = maxl; l > lev; l--) Greedy(q, l, kNow, cur, dcur);

    Visited &vis = Vis();
    std::vector<DI> W, sel, cand;
    for (int l = std::min(lev, maxl); l >= 0; l--)
    {
      SearchLayer(q, cur, l, efc_, kNow, 0, vis, W, u);  // W ascending by distance, excludes u
      Select(W, M_, sel);
      idt *lu = Links(u, l);
      lu[0] = (idt)sel.size();
      for (size_t i = 0; i < sel.size(); i++) lu[1 + i] = sel[i].second;
      size_t capl = l ? M_ : M0_;
      for (auto &s : sel)
      {
        idt w = s.second;
        idt *lw = Links(w, l);
        if (lw[0] < capl)
        {
          lw[1 + lw[0]++] = u;
          continue;
        }
        // full: re-select among the old neighbours and u; log what drops out
        cand.clear();
        cand.emplace_back(s.first, u);
        for (idt i = 1; i <= lw[0]; i++) cand.emplace_back(D(V(w), lw[i]), lw[i]);
        std::sort(cand.begin(), cand.end());
        std::vector<DI> keep;
        Select(cand, capl, keep);
        HistVec &h = HistOf(w, l);
        for (idt i = 1; i <= lw[0]; i++)
        {
          bool kept = false;
          for (auto &k : keep) kept |= k.second == lw[i];
          if (!kept) h.push({lw[i], u}), removed_++;
        }
        lw[0] = (idt)keep.size();
        for (size_t i = 0; i < keep.size(); i++) lw[1 + i] = keep[i].second;
      }
      if (!W.empty()) cur = W[0].second;
    }
    if (lev > maxl) eps_.push_back({u, u, lev});
  }

  // k nearest among local ids in [lo, v], on the graph as it was after insert v.
  // v == kNow: the current graph. Appends (dist, global id) to out.
  // dead: optional tombstones indexed by global id.
  void Search(const float *q, idt v, idt lo, size_t k, size_t ef, const uint8_t *dead,
              std::vector<std::pair<float, size_t>> &out, size_t *hops = nullptr) const
  {
    if (n_ == 0) return;
    if (v != kNow && v >= n_ - 1) v = kNow;
    // entry point that was current at v
    size_t e = eps_.size() - 1;
    if (v != kNow)
    {
      size_t a = 0, b = eps_.size();
      while (b - a > 1)
      {
        size_t m = (a + b) / 2;
        (eps_[m].version <= v ? a : b) = m;
      }
      e = a;
    }
    idt cur = eps_[e].ep;
    float dcur = D(q, cur);
    for (int l = eps_[e].level; l > 0; l--) Greedy(q, l, v, cur, dcur);
    std::vector<DI> W;
    SearchLayer(q, cur, 0, std::max(ef, k), v, lo, Vis(), W, kNow, dead, hops);
    for (size_t i = 0; i < W.size() && i < k; i++) out.emplace_back(W[i].first, base_ + W[i].second);
  }

  // Neighbour list of u in `layer` as of version v (sorted), for tests.
  void NeighborsAt(idt u, int layer, idt v, std::vector<idt> &out) const
  {
    out.clear();
    if (u >= n_ || (v != kNow && u > v) || layer > level_[u]) return;
    ForEach(u, layer, v, [&](idt w) { out.push_back(w); });
    std::sort(out.begin(), out.end());
  }
  int LevelOf(idt u) const { return level_[u]; }
  void EntryAt(idt v, idt &ep, int &level) const
  {
    size_t e = 0;
    for (size_t i = 0; i < eps_.size(); i++)
      if (eps_[i].version <= v) e = i;
    ep = eps_[e].ep, level = eps_[e].level;
  }

  size_t removed_edges() const { return removed_; }
  uint32_t HistLen(idt u) const { return hist0_[u].n; }  // layer 0
  size_t link_bytes() const
  {
    size_t b = cap_ * (M0_ + 1) * sizeof(idt);
    for (size_t i = 0; i < n_; i++) b += (size_t)level_[i] * (M_ + 1) * sizeof(idt);
    return b;
  }
  size_t hist_bytes() const
  {
    size_t b = cap_ * sizeof(HistVec);
    for (size_t i = 0; i < n_; i++)
    {
      b += hist0_[i].cap * sizeof(Hist);
      for (int l = 0; l < level_[i]; l++) b += sizeof(HistVec) + uhist_[i][l].cap * sizeof(Hist);
    }
    return b;
  }

 private:
  struct Entry
  {
    idt version;  // first version at which this entry point is current
    idt ep;
    int level;
  };

  const float *V(idt i) const { return vec_ + (size_t)i * dim_; }
  float D(const float *q, idt i) const { return fn_(q, V(i), param_); }
  idt *Links(idt u, int l) { return l ? upper_[u] + (size_t)(l - 1) * (M_ + 1) : &links0_[(size_t)u * (M0_ + 1)]; }
  const idt *Links(idt u, int l) const
  {
    return l ? upper_[u] + (size_t)(l - 1) * (M_ + 1) : &links0_[(size_t)u * (M0_ + 1)];
  }
  HistVec &HistOf(idt u, int l) { return l ? uhist_[u][l - 1] : hist0_[u]; }
  const HistVec &HistOf(idt u, int l) const { return l ? uhist_[u][l - 1] : hist0_[u]; }
  static Visited &Vis()
  {
    static thread_local Visited v;
    return v;
  }

  // Calls f(w) for every neighbour of u in layer l that existed at version v.
  template <class F>
  void ForEach(idt u, int l, idt v, F f) const
  {
    const idt *lu = Links(u, l);
    if (v == kNow)
    {
      for (idt i = 1; i <= lu[0]; i++) f(lu[i]);
      return;
    }
    for (idt i = 1; i <= lu[0]; i++)
      if (lu[i] <= v) f(lu[i]);
    const HistVec &h = HistOf(u, l);
    if (h.n == 0 || h.p[h.n - 1].removed <= v) return;
    uint32_t a = 0, b = h.n;  // first entry with removed > v
    while (a < b)
    {
      uint32_t m = (a + b) / 2;
      if (h.p[m].removed <= v) a = m + 1;
      else b = m;
    }
    HistCounters &c = Counters();
    c.slow_nodes++, c.scanned += h.n - a;
    for (uint32_t i = a; i < h.n; i++)
      if (h.p[i].nbr <= v) c.emitted++, f(h.p[i].nbr);
  }

  void Greedy(const float *q, int l, idt v, idt &cur, float &dcur) const
  {
    for (bool moved = true; moved;)
    {
      moved = false;
      idt best = cur;
      ForEach(cur, l, v, [&](idt w) {
        float d = D(q, w);
        if (d < dcur) dcur = d, best = w, moved = true;
      });
      cur = best;
    }
  }

  // Best-first search in one layer on the graph as of v. Every node can be
  // walked through; only ids >= lo (and not dead, and != skip) enter W.
  void SearchLayer(const float *q, idt ep, int l, size_t ef, idt v, idt lo, Visited &vis,
                   std::vector<DI> &W, idt skip, const uint8_t *dead = nullptr,
                   size_t *hops = nullptr) const
  {
    std::priority_queue<DI> top;                                         // worst on top
    std::priority_queue<DI, std::vector<DI>, std::greater<DI>> cand;     // best on top
    vis.reset(cap_);
    auto ok = [&](idt w) { return w >= lo && w != skip && !(dead && dead[base_ + w]); };
    float d = D(q, ep), bound = std::numeric_limits<float>::max();
    vis.test_set(ep);
    cand.emplace(d, ep);
    if (ok(ep)) top.emplace(d, ep), bound = d;
    size_t nh = 0;
    while (!cand.empty())
    {
      DI c = cand.top();
      if (c.first > bound && top.size() >= ef) break;
      cand.pop();
      nh++;
      ForEach(c.second, l, v, [&](idt w) {
        if (vis.test_set(w)) return;
        float dw = D(q, w);
        if (top.size() < ef || dw < bound)
        {
          cand.emplace(dw, w);
          if (ok(w))
          {
            top.emplace(dw, w);
            if (top.size() > ef) top.pop();
            if (top.size() >= ef) bound = top.top().first;
          }
        }
      });
    }
    if (hops) *hops += nh;
    W.resize(top.size());
    for (size_t i = top.size(); i-- > 0;) W[i] = top.top(), top.pop();
  }

  // HNSW neighbour-selection heuristic. C ascending by distance to the base node.
  void Select(const std::vector<DI> &C, size_t m, std::vector<DI> &out) const
  {
    out.clear();
    if (C.size() <= m)
    {
      out = C;
      return;
    }
    for (auto &c : C)
    {
      if (out.size() >= m) break;
      bool good = true;
      for (auto &s : out)
        if (fn_(V(c.second), V(s.second), param_) < c.first)
        {
          good = false;
          break;
        }
      if (good) out.push_back(c);
    }
  }

  const float *vec_;
  size_t dim_;
  hannlib::DISTFUNC<float> fn_;
  void *param_;
  size_t base_, cap_, M_, M0_, efc_;
  double mult_;
  std::mt19937_64 rng_;
  size_t n_ = 0, removed_ = 0;
  std::vector<idt> links0_;      // per node: [count][2M ids]
  std::vector<HistVec> hist0_;   // per node: removed layer-0 edges
  std::vector<idt *> upper_;     // per node with level > 0: level * [count][M ids]
  std::vector<HistVec *> uhist_; // per node with level > 0: one log per upper layer
  std::vector<int> level_;
  std::vector<Entry> eps_;       // entry-point history
};

class Index
{
 public:
  struct Stats
  {
    size_t queries = 0, graph_searches = 0, scans = 0, scanned = 0, single = 0, split = 0, hops = 0;
  };

  Index(size_t dim, size_t max_n, size_t M, size_t efc, size_t min_block, size_t scan_max)
      : space_(dim), dim_(dim), max_n_(max_n), M_(M), efc_(efc), scan_max_(scan_max)
  {
    fn_    = space_.get_dist_func();
    param_ = space_.get_dist_func_param();
    vec_.resize(max_n * dim);
    ts_.reserve(max_n);
    label_.reserve(max_n);
    dead_.assign(max_n, 0);
    for (size_t s = std::max<size_t>(min_block, 2);; s *= 2)
    {
      levels_.push_back(Level{s, {}});
      if (s >= max_n) break;
    }
  }

  // Timestamps must be non-decreasing across all calls.
  void AddBatch(const float *x, const int64_t *ts, const size_t *labels, size_t n, int threads)
  {
    size_t n0 = ts_.size();
    if (n0 + n > max_n_) throw std::runtime_error("mvcc: index is full");
    for (size_t i = 0; i < n; i++)
    {
      if ((i ? ts[i - 1] : (n0 ? ts_.back() : ts[0])) > ts[i])
        throw std::runtime_error("mvcc: timestamps must arrive in non-decreasing order");
    }
    std::memcpy(&vec_[n0 * dim_], x, n * dim_ * sizeof(float));
    ts_.insert(ts_.end(), ts, ts + n);
    label_.insert(label_.end(), labels, labels + n);
    int L = (int)levels_.size();
#pragma omp parallel for schedule(dynamic, 1) num_threads(std::max(1, std::min(threads, L)))
    for (int k = L - 1; k >= 0; k--)  // biggest graph first
    {
      Level &lv = levels_[k];
      for (size_t g = n0; g < n0 + n; g++)
      {
        size_t j = g / lv.S;
        if (j == lv.blocks.size())
          lv.blocks.emplace_back(new VGraph(vec_.data(), dim_, fn_, param_, j * lv.S,
                                            std::min(lv.S, max_n_ - j * lv.S), M_, efc_,
                                            1000003ull * k + j));
        lv.blocks[j]->Insert();
      }
    }
  }

  void Delete(const size_t *ids, size_t n)  // tombstones: still routed through, never returned
  {
    for (size_t i = 0; i < n; i++)
      if (ids[i] < ts_.size() && !dead_[ids[i]]) dead_[ids[i]] = 1, ndead_++;
  }

  // k nearest among vectors with t1 <= timestamp <= t2. out: (distance, label).
  void Search(const float *q, int64_t t1, int64_t t2, size_t k, std::vector<std::pair<float, size_t>> &out)
  {
    out.clear();
    stats_.queries++;
    size_t a = std::lower_bound(ts_.begin(), ts_.end(), t1) - ts_.begin();
    size_t e = std::upper_bound(ts_.begin(), ts_.end(), t2) - ts_.begin();  // exclusive
    if (a >= e) return;
    size_t b = e - 1, w = e - a;
    std::vector<std::pair<float, size_t>> res;
    const uint8_t *dead = ndead_ ? dead_.data() : nullptr;
    if (w <= scan_max_ || plan_ == 2) Scan(q, a, e, k, res);
    else
    {
      int K = 0;  // smallest level whose block holds both ends
      while (a / levels_[K].S != b / levels_[K].S) K++;
      size_t s = a / levels_[K].S * levels_[K].S;
      if (plan_ == 1) K = (int)levels_.size() - 1, s = 0;
      if (plan_ == 1 || K == 0 || (double)w >= tau_ * (double)(e - s))
      {
        stats_.single++;
        Graph(K, s, q, b, a, k, ef_, dead, res);
      }
      else
      {
        stats_.split++;
        size_t m = b / levels_[K - 1].S * levels_[K - 1].S;  // the level-(K-1) boundary in (a, b]
        size_t wl = m - a, wr = e - m;
        size_t efl = ef_, efr = ef_;
        if (ef_split_)
        {
          efl = std::max(k, (size_t)std::ceil((double)ef_ * wl / w));
          efr = std::max(k, (size_t)std::ceil((double)ef_ * wr / w));
        }
        if (wr <= scan_max_) Scan(q, m, e, k, res);
        else Graph(Fit(wr), m, q, b, m, k, efr, dead, res);          // prefix: exact snapshot
        if (wl <= scan_max_) Scan(q, a, m, k, res);
        else
        {
          int j = Fit(wl);
          Graph(j, m - levels_[j].S, q, m - 1, a, k, efl, dead, res);  // suffix of a closed block
        }
      }
    }
    std::sort(res.begin(), res.end());
    for (size_t i = 0; i < res.size() && i < k; i++) out.emplace_back(res[i].first, label_[res[i].second]);
  }

  size_t size() const { return ts_.size(); }
  size_t live() const { return ts_.size() - ndead_; }
  size_t num_levels() const { return levels_.size(); }
  size_t num_blocks(size_t k) const { return levels_[k].blocks.size(); }
  size_t block_size(size_t k) const { return levels_[k].S; }
  const VGraph &graph(size_t k, size_t j) const { return *levels_.at(k).blocks.at(j); }
  void set_ef(size_t v) { ef_ = v; }
  void set_plan(int v) { plan_ = v; }
  void set_tau(double v) { tau_ = v; }
  void set_ef_split(bool v) { ef_split_ = v; }
  void set_scan_max(size_t v) { scan_max_ = v; }
  Stats &stats() { return stats_; }
  void memory(size_t &links, size_t &hist, size_t &removed) const
  {
    links = hist = removed = 0;
    for (auto &lv : levels_)
      for (auto &g : lv.blocks) links += g->link_bytes(), hist += g->hist_bytes(), removed += g->removed_edges();
  }

 private:
  struct Level
  {
    size_t S;
    std::vector<std::unique_ptr<VGraph>> blocks;
  };

  int Fit(size_t w) const  // smallest level whose block size is >= w
  {
    int j = 0;
    while (levels_[j].S < w) j++;
    return j;
  }

  // Search block (k, start s) as of global id v, admitting global ids >= lo.
  void Graph(int k, size_t s, const float *q, size_t v, size_t lo, size_t kk, size_t ef,
             const uint8_t *dead, std::vector<std::pair<float, size_t>> &res)
  {
    const VGraph &g = *levels_[k].blocks[s / levels_[k].S];
    stats_.graph_searches++;
    g.Search(q, (idt)(v - s), (idt)(lo > s ? lo - s : 0), kk, ef, dead, res, &stats_.hops);
  }

  void Scan(const float *q, size_t a, size_t e, size_t k, std::vector<std::pair<float, size_t>> &res)
  {
    stats_.scans++;
    stats_.scanned += e - a;
    std::priority_queue<std::pair<float, size_t>> top;
    for (size_t i = a; i < e; i++)
    {
      if (dead_[i]) continue;
      float d = fn_(q, &vec_[i * dim_], param_);
      if (top.size() < k) top.emplace(d, i);
      else if (d < top.top().first) top.pop(), top.emplace(d, i);
    }
    for (; !top.empty(); top.pop()) res.push_back(top.top());
  }

  hannlib::L2Space space_;
  hannlib::DISTFUNC<float> fn_;
  void *param_;
  size_t dim_, max_n_, M_, efc_, scan_max_;
  size_t ef_ = 100, ndead_ = 0;
  int plan_ = 0;         // 0 auto, 1 top-level graph only (snapshot + filter), 2 exact scan
  double tau_ = 0.5;     // use one graph when at least this share of it is in the window
  bool ef_split_ = false;
  std::vector<float> vec_;
  std::vector<int64_t> ts_;
  std::vector<size_t> label_;
  std::vector<uint8_t> dead_;
  std::vector<Level> levels_;
  Stats stats_;
};
}  // namespace mvcc
