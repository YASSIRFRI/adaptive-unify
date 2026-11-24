#pragma once
// IVF-HSIG: range-filtered ANN with attribute segments, where an IVF coarse
// quantizer replaces the HNSW hierarchy and graph search at insert time.
//
//   * B attribute segments, in attribute order; segment j = [bounds_[j], bounds_[j+1]).
//   * An IVF index per segment: K centroids and K inverted lists each
//     (centroid sets C == B). A vector that moves to another segment is
//     re-assigned to that segment's nearest centroid, and a segment is
//     re-clustered once its contents have fully turned over.
//     Alternative (C == 1): one centroid set shared by all segments, lists
//     still per (segment, centroid); a move is then a plain list-to-list hop.
//   * HSIG property kept: every node stores, per segment, a distance-sorted
//     list of its nearest (diversified) neighbours IN that segment.
//     Neighbours are found by scanning the probed clusters, not by graph search.
//   * Insert / delete / move never need a graph traversal. In-edges of a node
//     are located through its own out-links plus the clusters around it.
//
// Distances come from hannlib's L2Space so QPS is comparable with HSIG.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

#include "hannlib/core/base.h"

namespace ivfhsig
{
typedef uint32_t idt;
typedef std::pair<float, idt> DI;

class Index
{
 public:
  struct Event
  {
    size_t n;        // live vectors when the rebalance ran
    size_t moves;    // vectors that changed segment
    size_t retrains; // segments re-clustered (per-segment centroids only)
    double seconds;
  };

  Index(size_t dim, size_t max_n, const std::vector<int64_t> &lower_bounds,
        const float *centroids, size_t C, size_t K, size_t M, size_t efc,
        size_t nprobe_build)
      : space_(dim), dim_(dim), max_n_(max_n), B_(lower_bounds.size()), C_(C), K_(K),
        M_(M), cap_(2 * M), col_(2 * M + 1), efc_(std::max(efc, M)),
        npb_(std::min(nprobe_build, K)), locks_(kStripes)
  {
    fn_    = space_.get_dist_func();
    param_ = space_.get_dist_func_param();
    bounds_.assign(B_ + 1, 0);
    for (size_t j = 0; j < B_; j++) bounds_[j] = lower_bounds[j];
    bounds_[0]  = std::numeric_limits<int64_t>::min();
    bounds_[B_] = std::numeric_limits<int64_t>::max();
    if (C_ != 1 && C_ != B_)
      throw std::runtime_error("centroid sets must be 1 (shared) or B (per segment)");
    per_seg_ = C_ > 1;
    centroids_.assign(centroids, centroids + C_ * K * dim);
    moved_in_.assign(B_, 0);
    vecs_.resize(max_n * dim);
    links_.resize(max_n * B_ * col_);
    attr_.resize(max_n);
    label_.resize(max_n);
    cent_of_.resize(max_n);
    pos_.resize(max_n);
    seg_of_.resize(max_n);
    deleted_.assign(max_n, 0);
    lists_.resize(B_ * K_);
    counts_.assign(B_, 0);
  }

  // ------------------------------------------------------------------ insert
  void AddBatch(const float *data, const int64_t *attrs, const size_t *labels,
                size_t n, int threads)
  {
    if (n_ + n > max_n_) throw std::runtime_error("index is full");
    const size_t base = n_;

    // nearest centroids of every new vector (parallel, read-only)
    std::vector<idt> probes(n * C_ * npb_);
    Parallel(n, threads,
             [&](size_t i)
             {
               std::vector<DI> cd;
               for (size_t c = 0; c < C_; c++)
               {
                 NearestCentroids(data + i * dim_, c, npb_, cd);
                 for (size_t p = 0; p < npb_; p++)
                   probes[(i * C_ + c) * npb_ + p] = cd[p].second;
               }
             });

    // register the batch in the inverted lists first, so batch-mates see
    // each other in the scan below (serial, cheap)
    for (size_t i = 0; i < n; i++)
    {
      idt id = (idt)(base + i);
      if (label2id_.count(labels[i]))
        throw std::runtime_error("The inserted element already exists");
      memcpy(&vecs_[id * dim_], data + i * dim_, dim_ * sizeof(float));
      attr_[id]            = attrs[i];
      label_[id]           = labels[i];
      label2id_[labels[i]] = id;
      deleted_[id]         = 0;
      memset(&links_[id * B_ * col_], 0, B_ * col_ * sizeof(idt));
      unsigned s   = SegFor(attrs[i]);
      seg_of_[id]  = (uint8_t)s;
      cent_of_[id] = probes[(i * C_ + CS(s)) * npb_];
      ListPush(s, id);
      counts_[s]++;
      std::pair<int64_t, idt> key(attrs[i], id);
      order_.insert(std::upper_bound(order_.begin(), order_.end(), key), key);
    }
    n_ += n;

    // forward links: for every segment, scan the probed clusters, keep the
    // efc nearest, diversify down to M. No graph is read.
    Parallel(n, threads,
             [&](size_t i)
             {
               idt v          = (idt)(base + i);
               const float *q = Vec(v);
               std::vector<DI> cand;
               for (size_t j = 0; j < B_; j++)
               {
                 cand.clear();
                 for (size_t p = 0; p < npb_; p++)
                 {
                   for (idt u : lists_[j * K_ + probes[(i * C_ + CS(j)) * npb_ + p]])
                   {
                     if (u == v) continue;
                     cand.emplace_back(D(q, Vec(u)), u);
                   }
                 }
                 if (cand.empty()) continue;
                 size_t keep = std::min(efc_, cand.size());
                 std::partial_sort(cand.begin(), cand.begin() + keep,
                                   cand.end());
                 cand.resize(keep);
                 if (cand.size() > M_) Diversify(cand, M_);
                 idt *l = L(v, j);
                 l[0]   = (idt)cand.size();
                 for (size_t t = 0; t < cand.size(); t++)
                   l[1 + t] = cand[t].second;
               }
             });

    // reverse links: neighbour w gets v in its column seg(v)
    Parallel(n, threads,
             [&](size_t i)
             {
               idt v      = (idt)(base + i);
               unsigned s = seg_of_[v];
               std::vector<idt> out;
               OutLinks(v, out);
               for (idt w : out)
               {
                 std::lock_guard<std::mutex> g(Lock(w));
                 AddLinkLocked(w, s, v);
               }
             });

    if (auto_balance_ > 0 && live() >= B_)
    {
      size_t mx = *std::max_element(counts_.begin(), counts_.end());
      if ((double)mx > auto_balance_ * (double)live() / (double)B_)
        Rebalance(threads);
    }
  }

  // ------------------------------------------------------------------ delete
  void Delete(const size_t *labels, size_t n, int threads)
  {
    std::vector<std::pair<idt, unsigned>> gone;
    for (size_t i = 0; i < n; i++)
    {
      auto it = label2id_.find(labels[i]);
      if (it == label2id_.end()) throw std::runtime_error("label not found");
      idt v = it->second;
      label2id_.erase(it);
      deleted_[v] = 1;
      unsigned s  = seg_of_[v];
      ListRemove(s, v);
      counts_[s]--;
      std::pair<int64_t, idt> key(attr_[v], v);
      order_.erase(std::lower_bound(order_.begin(), order_.end(), key));
      gone.emplace_back(v, s);
    }
    n_deleted_ += n;
    Parallel(gone.size(), threads, [&](size_t i)
             { RepairInEdges(gone[i].first, gone[i].second, -1); });
  }

  // --------------------------------------------------------------- rebalance
  // Slide the segment boundaries to the current attribute quantiles and move
  // the vectors that changed segment. Stop-the-world.
  size_t Rebalance(int threads)
  {
    auto t0     = std::chrono::steady_clock::now();
    size_t nliv = order_.size();
    if (nliv < B_) return 0;
    for (size_t j = 1; j < B_; j++) bounds_[j] = order_[j * nliv / B_].first;

    struct Move { idt v; unsigned from, to; };
    std::vector<Move> moves;
    for (auto &pr : order_)
    {
      unsigned ns = SegFor(pr.first);
      if (ns != seg_of_[pr.second]) moves.push_back({pr.second, seg_of_[pr.second], ns});
    }
    // per-segment IVF: a moved vector needs its nearest centroid in the new segment
    std::vector<idt> newc;
    if (per_seg_)
    {
      newc.resize(moves.size());
      Parallel(moves.size(), threads, [&](size_t i)
               { newc[i] = NearestCentroid(Vec(moves[i].v), moves[i].to); });
    }
    for (size_t i = 0; i < moves.size(); i++)
    {
      idt v = moves[i].v;
      ListRemove(moves[i].from, v);
      seg_of_[v] = (uint8_t)moves[i].to;
      if (per_seg_) cent_of_[v] = newc[i];
      ListPush(moves[i].to, v);
      counts_[moves[i].from]--;
      counts_[moves[i].to]++;
      moved_in_[moves[i].to]++;
    }
    // Re-file links. A rebalance moves a sizeable fraction of the index, so
    // one pass over every node's lists is cheaper and exact: any link whose
    // target now lives in another segment is moved to that segment's column,
    // and links to deleted nodes are dropped. Each thread only writes the
    // node it owns, so no locks are needed.
    if (!moves.empty())
      Parallel(n_, threads, [&](size_t u) { SweepNode((idt)u); });
    // Re-cluster a segment once as many vectors have moved in as it holds:
    // its centroids were fitted to data that has since left.
    size_t retrains = 0;
    if (per_seg_)
      for (unsigned j = 0; j < B_; j++)
        if (counts_[j] > 0 && moved_in_[j] >= counts_[j])
        {
          Retrain(j, threads);
          moved_in_[j] = 0;
          retrains++;
        }
    Event ev;
    ev.n        = nliv;
    ev.retrains = retrains;
    ev.moves    = moves.size();
    ev.seconds = std::chrono::duration<double>(
                     std::chrono::steady_clock::now() - t0)
                     .count();
    log_.push_back(ev);
    return moves.size();
  }

  // ------------------------------------------------------------------ search
  // strategy 0: graph search over the link columns of the activated segments,
  //             seeded from the nearest cluster (IVF replaces the hierarchy)
  // strategy 1: plain IVF scan of the nprobe nearest clusters
  void Search(const float *q, int64_t lo, int64_t hi, size_t k,
              std::vector<std::pair<float, size_t>> &out) const
  {
    out.clear();
    if (hi < lo || live() == 0) return;
    const unsigned ja = SegFor(lo), jb = SegFor(hi);
    const size_t nA = jb - ja + 1;
    static thread_local std::vector<DI> cd;

    if (strategy_ == 1)
    {
      std::priority_queue<DI> top;
      for (unsigned j = ja; j <= jb; j++)
      {
        if (per_seg_ || j == ja) NearestCentroids(q, CS(j), std::min(nprobe_, K_), cd);
        for (auto &c : cd)
          for (idt u : lists_[j * K_ + c.second])
          {
            if (attr_[u] < lo || attr_[u] > hi) continue;
            float d = D(q, Vec(u));
            if (top.size() < k)
              top.emplace(d, u);
            else if (d < top.top().first)
            {
              top.pop();
              top.emplace(d, u);
            }
          }
      }
      Emit(top, k, out);
      return;
    }

    static thread_local std::vector<uint32_t> vis;
    static thread_local uint32_t tag = 0;
    if (vis.size() < max_n_) vis.assign(max_n_, 0);
    if (++tag == 0)
    {
      std::fill(vis.begin(), vis.end(), 0);
      tag = 1;
    }

    const size_t ef = std::max(ef_, k);
    std::priority_queue<DI> top;                                    // results
    std::priority_queue<DI, std::vector<DI>, std::greater<DI>> cand;  // frontier
    float lb = std::numeric_limits<float>::max();
    auto visit = [&](idt u)
    {
      if (vis[u] == tag) return;
      vis[u]  = tag;
      float d = D(q, Vec(u));
      if (top.size() < ef || lb > d)
      {
        cand.emplace(d, u);
        if (!deleted_[u] && attr_[u] >= lo && attr_[u] <= hi)
        {
          top.emplace(d, u);
          if (top.size() > ef) top.pop();
        }
        if (!top.empty()) lb = top.top().first;
      }
    };

    // entry points: a few members of the nearest cluster in each activated segment
    const size_t per_seed = std::max<size_t>(2, kSeeds / nA);
    size_t seeded = 0, want = std::min<size_t>(4, K_);
    while (true)
    {
      for (unsigned j = ja; j <= jb; j++)
      {
        if (per_seg_ || j == ja) NearestCentroids(q, CS(j), want, cd);
        size_t got = 0;
        for (auto &c : cd)
        {
          if (got >= per_seed) break;
          const auto &l = lists_[j * K_ + c.second];
          size_t m      = std::min(per_seed - got, l.size());
          for (size_t t = 0; t < m; t++) visit(l[t]);
          got += m;
        }
        seeded += got;
      }
      if (seeded > 0 || want >= K_) break;
      want = K_;  // rare: nothing near the query in these segments
    }

    // same activated-links budget as HSIG's base layer
    const size_t al_slot = std::max<size_t>(1, al_ / nA) * 2;
    while (!cand.empty())
    {
      DI cur = cand.top();
      if (cur.first > lb && top.size() == ef) break;
      cand.pop();
      for (unsigned j = ja; j <= jb; j++)
      {
        const idt *l = L(cur.second, j);
        size_t m     = std::min<size_t>(l[0], al_slot);
        for (size_t t = 0; t < m; t++) visit(l[1 + t]);
      }
    }
    Emit(top, k, out);
  }

  // ------------------------------------------------------------- diagnostics
  // Links whose target is deleted or no longer in the column's segment.
  std::pair<size_t, size_t> CountStale() const
  {
    size_t stale = 0, total = 0;
    for (idt u = 0; u < n_; u++)
    {
      if (deleted_[u]) continue;
      for (size_t j = 0; j < B_; j++)
      {
        const idt *l = L(u, j);
        for (idt t = 0; t < l[0]; t++)
        {
          total++;
          if (deleted_[l[1 + t]] || seg_of_[l[1 + t]] != j) stale++;
        }
      }
    }
    return {stale, total};
  }

  size_t live() const { return n_ - n_deleted_; }
  size_t size() const { return n_; }
  size_t num_segments() const { return B_; }
  const std::vector<size_t> &counts() const { return counts_; }
  const std::vector<int64_t> &bounds() const { return bounds_; }
  const std::vector<Event> &log() const { return log_; }
  void set_ef(size_t v) { ef_ = v; }
  void set_al(size_t v) { al_ = v; }
  void set_nprobe(size_t v) { nprobe_ = v; }
  void set_strategy(int v) { strategy_ = v; }
  void set_auto_balance(double v) { auto_balance_ = v; }
  void set_repair_nprobe(size_t v) { repair_nprobe_ = std::min(v, K_); }

 private:
  static const size_t kStripes = 65536;
  static const size_t kSeeds   = 32;

  inline float D(const float *a, const float *b) const
  {
    return fn_(a, b, param_);
  }
  inline const float *Vec(idt u) const { return &vecs_[(size_t)u * dim_]; }
  inline idt *L(idt u, size_t j) { return &links_[((size_t)u * B_ + j) * col_]; }
  inline const idt *L(idt u, size_t j) const
  {
    return &links_[((size_t)u * B_ + j) * col_];
  }
  inline std::mutex &Lock(idt u) { return locks_[u & (kStripes - 1)]; }

  unsigned SegFor(int64_t a) const
  {
    return (unsigned)(std::upper_bound(bounds_.begin() + 1,
                                       bounds_.begin() + B_, a) -
                      bounds_.begin() - 1);
  }

  // centroid set used by segment j
  inline size_t CS(size_t j) const { return per_seg_ ? j : 0; }

  idt NearestCentroid(const float *q, unsigned seg) const
  {
    const float *base = &centroids_[CS(seg) * K_ * dim_];
    idt best = 0;
    float bd = std::numeric_limits<float>::max();
    for (size_t c = 0; c < K_; c++)
    {
      float d = D(q, base + c * dim_);
      if (d < bd)
      {
        bd   = d;
        best = (idt)c;
      }
    }
    return best;
  }

  // Lloyd iterations on segment j's current members, warm-started from its
  // old centroids, then rebuild its inverted lists. Links are untouched:
  // they do not depend on the clustering.
  void Retrain(unsigned j, int threads)
  {
    std::vector<idt> mem;
    for (size_t c = 0; c < K_; c++)
      mem.insert(mem.end(), lists_[j * K_ + c].begin(), lists_[j * K_ + c].end());
    if (mem.empty()) return;
    float *base = &centroids_[CS(j) * K_ * dim_];
    const size_t step = std::max<size_t>(1, mem.size() / (64 * K_));  // sample
    std::vector<idt> asg(mem.size());
    for (int it = 0; it < 5; it++)
    {
      Parallel(mem.size() / step, threads, [&](size_t i)
               { asg[i * step] = NearestCentroid(Vec(mem[i * step]), j); });
      std::vector<double> sum(K_ * dim_, 0.0);
      std::vector<size_t> cnt(K_, 0);
      for (size_t i = 0; i + step <= mem.size(); i += step)
      {
        const float *x = Vec(mem[i]);
        double *srow   = &sum[asg[i] * dim_];
        for (size_t d = 0; d < dim_; d++) srow[d] += x[d];
        cnt[asg[i]]++;
      }
      for (size_t c = 0; c < K_; c++)
        if (cnt[c])
          for (size_t d = 0; d < dim_; d++)
            base[c * dim_ + d] = (float)(sum[c * dim_ + d] / cnt[c]);
    }
    Parallel(mem.size(), threads,
             [&](size_t i) { asg[i] = NearestCentroid(Vec(mem[i]), j); });
    for (size_t c = 0; c < K_; c++) lists_[j * K_ + c].clear();
    for (size_t i = 0; i < mem.size(); i++)
    {
      cent_of_[mem[i]] = asg[i];
      ListPush(j, mem[i]);
    }
  }

  void NearestCentroids(const float *q, size_t set, size_t n,
                        std::vector<DI> &out) const
  {
    const float *base = &centroids_[set * K_ * dim_];
    out.resize(K_);
    for (size_t c = 0; c < K_; c++)
      out[c] = DI(D(q, base + c * dim_), (idt)c);
    if (n < K_)
    {
      std::partial_sort(out.begin(), out.begin() + n, out.end());
      out.resize(n);
    }
    else
      std::sort(out.begin(), out.end());
  }

  void ListPush(unsigned s, idt v)
  {
    auto &l = lists_[s * K_ + cent_of_[v]];
    pos_[v] = (idt)l.size();
    l.push_back(v);
  }

  void ListRemove(unsigned s, idt v)
  {
    auto &l      = lists_[s * K_ + cent_of_[v]];
    idt p        = pos_[v];
    l[p]         = l.back();
    pos_[l[p]]   = p;
    l.pop_back();
  }

  // cand is sorted by distance to the base node. HNSW's diversity rule.
  void Diversify(std::vector<DI> &cand, size_t limit) const
  {
    std::vector<DI> keep;
    keep.reserve(limit);
    for (auto &c : cand)
    {
      if (keep.size() >= limit) break;
      bool good = true;
      for (auto &k : keep)
        if (D(Vec(k.second), Vec(c.second)) < c.first)
        {
          good = false;
          break;
        }
      if (good) keep.push_back(c);
    }
    cand.swap(keep);
  }

  void OutLinks(idt v, std::vector<idt> &out)
  {
    std::lock_guard<std::mutex> g(Lock(v));
    for (size_t j = 0; j < B_; j++)
    {
      const idt *l = L(v, j);
      out.insert(out.end(), l + 1, l + 1 + l[0]);
    }
  }

  bool AddLinkLocked(idt u, size_t j, idt v)
  {
    idt *l = L(u, j);
    idt n  = l[0];
    for (idt t = 0; t < n; t++)
      if (l[1 + t] == v) return false;
    std::vector<DI> c;
    c.reserve(n + 1);
    c.emplace_back(D(Vec(u), Vec(v)), v);
    for (idt t = 0; t < n; t++) c.emplace_back(D(Vec(u), Vec(l[1 + t])), l[1 + t]);
    std::sort(c.begin(), c.end());
    if (n >= cap_) Diversify(c, cap_);
    l[0] = (idt)c.size();
    for (size_t t = 0; t < c.size(); t++) l[1 + t] = c[t].second;
    return true;
  }

  bool RemoveLinkLocked(idt u, size_t j, idt v)
  {
    idt *l = L(u, j);
    idt n  = l[0];
    for (idt t = 0; t < n; t++)
      if (l[1 + t] == v)
      {
        for (idt r = t; r + 1 < n; r++) l[1 + r] = l[2 + r];
        l[0] = n - 1;
        return true;
      }
    return false;
  }

  // v left segment `from` (and, if to >= 0, joined segment `to`). Every node
  // that lists v in column `from` must drop it / re-file it under `to`.
  // In-neighbours are close to v, so look at v's own out-links and at the
  // members of the clusters nearest to v -- no reverse index, no full scan.
  // Used for single deletes; approximate (search skips any link it misses,
  // and the next rebalance sweep removes it).
  void RepairInEdges(idt v, unsigned from, int to)
  {
    std::vector<idt> U;
    OutLinks(v, U);
    if (repair_nprobe_ > 0)
    {
      std::vector<DI> cd;
      for (size_t j = 0; j < B_; j++)
      {
        if (per_seg_ || j == 0) NearestCentroids(Vec(v), CS(j), repair_nprobe_, cd);
        for (auto &c : cd)
        {
          const auto &l = lists_[j * K_ + c.second];
          U.insert(U.end(), l.begin(), l.end());
        }
      }
    }
    std::sort(U.begin(), U.end());
    U.erase(std::unique(U.begin(), U.end()), U.end());
    for (idt u : U)
    {
      if (u == v) continue;
      std::lock_guard<std::mutex> g(Lock(u));
      if (RemoveLinkLocked(u, from, v) && to >= 0) AddLinkLocked(u, to, v);
    }
  }

  void SweepNode(idt u)
  {
    if (deleted_[u]) return;
    std::vector<idt> misplaced;
    for (size_t j = 0; j < B_; j++)
    {
      idt *l = L(u, j);
      idt n = l[0], w = 0;
      for (idt t = 0; t < n; t++)
      {
        idt x = l[1 + t];
        if (deleted_[x]) continue;
        if (seg_of_[x] != j)
        {
          misplaced.push_back(x);
          continue;
        }
        l[1 + w++] = x;
      }
      l[0] = w;
    }
    for (idt x : misplaced) AddLinkLocked(u, seg_of_[x], x);
  }

  void Emit(std::priority_queue<DI> &top, size_t k,
            std::vector<std::pair<float, size_t>> &out) const
  {
    while (top.size() > k) top.pop();
    out.resize(top.size());
    for (size_t i = out.size(); i-- > 0;)
    {
      out[i] = {top.top().first, label_[top.top().second]};
      top.pop();
    }
  }

  template <class F>
  static void Parallel(size_t n, int threads, F fn)
  {
    if (threads <= 1 || n < 64)
    {
      for (size_t i = 0; i < n; i++) fn(i);
      return;
    }
    std::atomic<size_t> next(0);
    const size_t grain = 16;
    std::vector<std::thread> ts;
    for (int t = 0; t < threads; t++)
      ts.emplace_back(
          [&]
          {
            while (true)
            {
              size_t b = next.fetch_add(grain);
              if (b >= n) break;
              size_t e = std::min(n, b + grain);
              for (size_t i = b; i < e; i++) fn(i);
            }
          });
    for (auto &t : ts) t.join();
  }

  hannlib::L2Space space_;
  hannlib::DISTFUNC<float> fn_;
  void *param_;
  size_t dim_, max_n_, B_, C_, K_, M_, cap_, col_, efc_, npb_;
  bool per_seg_ = false;
  std::vector<size_t> moved_in_;  // vectors moved into each segment since its last clustering
  size_t n_ = 0, n_deleted_ = 0;
  size_t ef_ = 10, al_ = 16, nprobe_ = 8, repair_nprobe_ = 4;
  int strategy_        = 0;
  double auto_balance_ = 0.0;  // rebalance when max segment > x * mean; 0 = never

  std::vector<float> vecs_, centroids_;
  std::vector<idt> links_;                       // n x B x (1 + 2M)
  std::vector<int64_t> attr_, bounds_;
  std::vector<size_t> label_, counts_;
  std::vector<idt> cent_of_, pos_;
  std::vector<uint8_t> seg_of_, deleted_;
  std::vector<std::vector<idt>> lists_;          // B x K inverted lists
  // centroids_: C x K x dim, C = B (per segment) or 1 (shared)
  std::vector<std::pair<int64_t, idt>> order_;   // live vectors sorted by attribute
  std::unordered_map<size_t, idt> label2id_;
  std::vector<std::mutex> locks_;
  std::vector<Event> log_;
};
}  // namespace ivfhsig
