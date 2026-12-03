#pragma once
// IVF-HSIG: range-filtered ANN with attribute segments, where an IVF coarse
// quantizer replaces the HNSW hierarchy and graph search at insert time.
//
//   * B attribute segments, in attribute order;
//     segment s = [segment_bounds_[s], segment_bounds_[s+1]).
//   * An IVF index per segment: K centroids and K inverted lists each
//     (codebooks C == B). A vector that moves to another segment is
//     re-assigned to that segment's nearest centroid, and a segment is
//     re-clustered once its contents have fully turned over.
//     Alternative (C == 1): one codebook shared by all segments, lists
//     still per (segment, cluster); a move is then a plain list-to-list hop.
//   * HSIG property kept: every node stores, per segment, a distance-sorted
//     list of its nearest (diversified) neighbours IN that segment.
//     Neighbours are found by scanning the probed clusters, not by graph
//     search.
//   * Insert / delete / move never need a graph traversal. In-edges of a node
//     are located through its own out-links plus the clusters around it.
//
// Terminology
//   node id    internal dense index in [0, size()), never reused
//   label      user-facing id, mapped to a node id
//   segment    attribute range; every node lives in exactly one
//   cluster    one IVF centroid and its inverted list (per segment)
//   link list  per (node, segment): [count, neighbour_0 .. neighbour_{2M-1}]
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
typedef uint32_t ID;                      // node id (also used for cluster ids)
typedef std::pair<float, ID> DistanceID;  // (distance, id): sorts by distance

// Which centroids a segment clusters its vectors with.
// 1. shared: a single codebook of K centroids, trained on all the data, is used
// by every segment.
// 2. per segment: each of the B segments has its own K centroids,
// trained only on that segment's vectors.
enum class CentroidMode
{
  // one codebook, used by every segment
  Shared,
  // each segment has its own codebook
  PerSegment,
};

// How Search() looks for the nearest neighbours in the covered segments.
enum class SearchStrategy
{
  // walk the per-segment link lists, entering through the nearest clusters
  Graph,
  // scan the inverted lists of the nearest clusters; the links are not used
  IvfScan,
};

class Index
{
 public:
  struct RebalanceEvent
  {
    // USED FOR EVALS ONLY
    // live vectors when the rebalance ran
    size_t live_count;
    // vectors that changed segment
    size_t num_moved;
    // segments re-clustered (per-segment centroids only)
    size_t num_retrained;
    // wall time the rebalance took
    double seconds;
  };

  // segment_lower_bounds: lower attribute bound of each of the B segments
  // centroids:            clusters_per_segment x dim for kShared,
  //                       B x clusters_per_segment x dim for kPerSegment
  Index(const size_t dim, const size_t capacity,
        const std::vector<int64_t>& segment_lower_bounds,
        const float* const centroids, const CentroidMode centroid_mode,
        const size_t clusters_per_segment, const size_t max_neighbors,
        const size_t ef_construction, const size_t build_nprobe)
      : space_(dim),
        dim_(dim),
        capacity_(capacity),
        num_segments_(segment_lower_bounds.size()),
        num_codebooks_(centroid_mode == CentroidMode::PerSegment
                           ? segment_lower_bounds.size()
                           : 1),
        clusters_per_segment_(clusters_per_segment),
        max_neighbors_(max_neighbors),
        max_links_per_segment_(2 * max_neighbors),
        link_list_stride_(2 * max_neighbors + 1),
        ef_construction_(std::max(ef_construction, max_neighbors)),
        build_nprobe_(std::min(build_nprobe, clusters_per_segment)),
        centroid_mode_(centroid_mode),
        node_locks_(kNumLockStripes)
  {
    distance_func_       = space_.get_dist_func();
    distance_func_param_ = space_.get_dist_func_param();

    segment_bounds_.assign(num_segments_ + 1, 0);
    for (size_t s = 0; s < num_segments_; s++)
    {
      segment_bounds_[s] = segment_lower_bounds[s];
    }
    segment_bounds_[0]             = std::numeric_limits<int64_t>::min();
    segment_bounds_[num_segments_] = std::numeric_limits<int64_t>::max();

    centroids_.assign(centroids,
                      centroids + num_codebooks_ * clusters_per_segment_ * dim);
    moved_in_since_retrain_.assign(num_segments_, 0);
    vectors_.resize(capacity * dim);
    neighbor_links_.resize(capacity * num_segments_ * link_list_stride_);
    attribute_.resize(capacity);
    label_of_.resize(capacity);
    cluster_of_.resize(capacity);
    position_in_list_.resize(capacity);
    segment_of_.resize(capacity);
    is_deleted_.assign(capacity, 0);
    inverted_lists_.resize(num_segments_ * clusters_per_segment_);
    segment_sizes_.assign(num_segments_, 0);
  }

  // ------------------------------------------------------------------ insert
  void AddBatch(const float* data, const int64_t* attributes,
                const size_t* labels, size_t count, int threads)
  {
    if (num_inserted_ + count > capacity_)
    {
      throw std::runtime_error("index is full");
    }
    const size_t first_id = num_inserted_;

    // For every new vector and every codebook, the build_nprobe_ nearest
    // clusters (parallel, read-only).
    std::vector<ID> probed_clusters(count * num_codebooks_ * build_nprobe_);
    auto probed = [&](size_t i, size_t codebook, size_t rank) -> ID&
    {
      return probed_clusters[(i * num_codebooks_ + codebook) * build_nprobe_ +
                             rank];
    };

    ParallelFor(
        count, threads,
        [&](size_t i)
        {
          std::vector<DistanceID> nearest;
          for (size_t codebook = 0; codebook < num_codebooks_; codebook++)
          {
            NearestCentroids(data + i * dim_, codebook, build_nprobe_, nearest);
            for (size_t rank = 0; rank < build_nprobe_; rank++)
            {
              probed(i, codebook, rank) = nearest[rank].second;
            }
          }
        });

    // Register the batch in the inverted lists first, so batch-mates see
    // each other in the scan below (serial, cheap).
    for (size_t i = 0; i < count; i++)
    {
      ID node = (ID)(first_id + i);
      if (id_of_label_.count(labels[i]))
      {
        throw std::runtime_error("The inserted element already exists");
      }
      memcpy(&vectors_[node * dim_], data + i * dim_, dim_ * sizeof(float));
      attribute_[node]        = attributes[i];
      label_of_[node]         = labels[i];
      id_of_label_[labels[i]] = node;
      is_deleted_[node]       = 0;
      memset(&neighbor_links_[node * num_segments_ * link_list_stride_], 0,
             num_segments_ * link_list_stride_ * sizeof(ID));
      unsigned segment  = GetSegmentForAttribute(attributes[i]);
      segment_of_[node] = (uint8_t)segment;
      cluster_of_[node] = probed(i, GetCodebook(segment), 0);
      AddToInvertedList(segment, node);
      segment_sizes_[segment]++;
      std::pair<int64_t, ID> key(attributes[i], node);
      sorted_by_attribute_.insert(
          std::upper_bound(sorted_by_attribute_.begin(),
                           sorted_by_attribute_.end(), key),
          key);
    }
    num_inserted_ += count;

    // Forward links: for every segment, scan the probed clusters, keep the
    // ef_construction_ nearest, diversify down to max_neighbors_. No graph is
    // read.
    ParallelFor(count, threads,
                [&](size_t i)
                {
                  ID node            = (ID)(first_id + i);
                  const float* query = GetVector(node);
                  std::vector<DistanceID> candidates;
                  for (size_t segment = 0; segment < num_segments_; segment++)
                  {
                    candidates.clear();
                    for (size_t rank = 0; rank < build_nprobe_; rank++)
                    {
                      ID cluster = probed(i, GetCodebook(segment), rank);
                      for (ID other : GetInvertedList(segment, cluster))
                      {
                        if (other == node)
                        {
                          continue;
                        }
                        candidates.emplace_back(
                            CalculateDistance(query, GetVector(other)), other);
                      }
                    }
                    if (candidates.empty())
                    {
                      continue;
                    }
                    size_t keep = std::min(ef_construction_, candidates.size());
                    std::partial_sort(candidates.begin(),
                                      candidates.begin() + keep,
                                      candidates.end());
                    candidates.resize(keep);
                    if (candidates.size() > max_neighbors_)
                    {
                      Diversify(candidates, max_neighbors_);
                    }
                    ID* links = GetLinks(node, segment);
                    links[0]  = (ID)candidates.size();
                    for (size_t t = 0; t < candidates.size(); t++)
                    {
                      links[1 + t] = candidates[t].second;
                    }
                  }
                });

    // Reverse links: each out-neighbour gets `node` in its list for
    // segment_of_[node].
    ParallelFor(count, threads,
                [&](size_t i)
                {
                  ID node          = (ID)(first_id + i);
                  unsigned segment = segment_of_[node];
                  std::vector<ID> out_neighbors;
                  CollectOutLinks(node, out_neighbors);
                  for (ID neighbor : out_neighbors)
                  {
                    std::lock_guard<std::mutex> guard(GetLock(neighbor));
                    AddLinkLocked(neighbor, segment, node);
                  }
                });

    if (auto_rebalance_ratio_ > 0 && live_count() >= num_segments_)
    {
      size_t largest =
          *std::max_element(segment_sizes_.begin(), segment_sizes_.end());
      double mean = (double)live_count() / (double)num_segments_;
      if ((double)largest > auto_rebalance_ratio_ * mean)
      {
        Rebalance(threads);
      }
    }
  }

  // ------------------------------------------------------------------ delete
  void Delete(const size_t* labels, size_t count, int threads)
  {
    std::vector<std::pair<ID, unsigned>> removed;  // (node, its segment)
    for (size_t i = 0; i < count; i++)
    {
      auto it = id_of_label_.find(labels[i]);
      if (it == id_of_label_.end())
      {
        throw std::runtime_error("label not found");
      }
      ID node = it->second;
      id_of_label_.erase(it);
      is_deleted_[node] = 1;
      unsigned segment  = segment_of_[node];
      RemoveFromInvertedList(segment, node);
      segment_sizes_[segment]--;
      std::pair<int64_t, ID> key(attribute_[node], node);
      sorted_by_attribute_.erase(std::lower_bound(
          sorted_by_attribute_.begin(), sorted_by_attribute_.end(), key));
      removed.emplace_back(node, segment);
    }
    num_deleted_ += count;
    ParallelFor(removed.size(), threads, [&](size_t i)
                { RepairInEdges(removed[i].first, removed[i].second, -1); });
  }

  // --------------------------------------------------------------- rebalance
  // Slide the segment boundaries to the current attribute quantiles and move
  // the vectors that changed segment. Stop-the-world.
  size_t Rebalance(int threads)
  {
    auto start_time = std::chrono::steady_clock::now();
    size_t num_live = sorted_by_attribute_.size();
    if (num_live < num_segments_)
    {
      return 0;
    }
    for (size_t s = 1; s < num_segments_; s++)
    {
      segment_bounds_[s] =
          sorted_by_attribute_[s * num_live / num_segments_].first;
    }

    struct Move
    {
      ID node;
      unsigned from, to;
    };
    std::vector<Move> moves;
    for (auto& entry : sorted_by_attribute_)
    {
      ID node              = entry.second;
      unsigned new_segment = GetSegmentForAttribute(entry.first);
      if (new_segment != segment_of_[node])
      {
        moves.push_back({node, segment_of_[node], new_segment});
      }
    }

    // Per-segment IVF: a moved vector needs its nearest centroid in the new
    // segment.
    std::vector<ID> new_cluster;
    if (HasPerSegmentCentroids())
    {
      new_cluster.resize(moves.size());
      ParallelFor(moves.size(), threads,
                  [&](size_t i)
                  {
                    new_cluster[i] =
                        NearestCentroid(GetVector(moves[i].node), moves[i].to);
                  });
    }
    for (size_t i = 0; i < moves.size(); i++)
    {
      const Move& m = moves[i];
      RemoveFromInvertedList(m.from, m.node);
      segment_of_[m.node] = (uint8_t)m.to;
      if (HasPerSegmentCentroids())
      {
        cluster_of_[m.node] = new_cluster[i];
      }
      AddToInvertedList(m.to, m.node);
      segment_sizes_[m.from]--;
      segment_sizes_[m.to]++;
      moved_in_since_retrain_[m.to]++;
    }

    // Re-file links. A rebalance moves a sizeable fraction of the index, so
    // one pass over every node's lists is cheaper and exact: any link whose
    // target now lives in another segment is moved to that segment's list,
    // and links to deleted nodes are dropped. Each thread only writes the
    // node it owns, so no locks are needed.
    if (!moves.empty())
    {
      ParallelFor(num_inserted_, threads,
                  [&](size_t node) { RefileLinks((ID)node); });
    }

    // Re-cluster a segment once as many vectors have moved in as it holds:
    // its centroids were fitted to data that has since left.
    size_t num_retrained = 0;
    if (HasPerSegmentCentroids())
    {
      for (unsigned s = 0; s < num_segments_; s++)
      {
        if (segment_sizes_[s] > 0 &&
            moved_in_since_retrain_[s] >= segment_sizes_[s])
        {
          Retrain(s, threads);
          moved_in_since_retrain_[s] = 0;
          num_retrained++;
        }
      }
    }

    RebalanceEvent event;
    event.live_count    = num_live;
    event.num_moved     = moves.size();
    event.num_retrained = num_retrained;
    event.seconds       = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - start_time)
                        .count();
    rebalance_log_.push_back(event);
    return moves.size();
  }

  // ------------------------------------------------------------------ search
  // Returns up to k (distance, label) pairs, nearest first. How the covered
  // segments are searched is chosen by set_search_strategy().
  void Search(const float* query, int64_t lo, int64_t hi, size_t k,
              std::vector<std::pair<float, size_t>>& out) const
  {
    out.clear();
    if (hi < lo || live_count() == 0)
    {
      return;
    }
    const unsigned first_segment = GetSegmentForAttribute(lo);
    const unsigned last_segment  = GetSegmentForAttribute(hi);

    switch (search_strategy_)
    {
      case SearchStrategy::Graph:
        SearchGraph(query, lo, hi, k, first_segment, last_segment, out);
        break;
      case SearchStrategy::IvfScan:
        SearchIvfScan(query, lo, hi, k, first_segment, last_segment, out);
        break;
    }
  }

  // ------------------------------------------------------------- diagnostics
  // (stale, total): links whose target is deleted or no longer in the list's
  // segment.
  std::pair<size_t, size_t> CountStale() const
  {
    size_t stale = 0, total = 0;
    for (ID node = 0; node < num_inserted_; node++)
    {
      if (is_deleted_[node])
      {
        continue;
      }
      for (size_t s = 0; s < num_segments_; s++)
      {
        const ID* links = GetLinks(node, s);
        for (ID t = 0; t < links[0]; t++)
        {
          ID target = links[1 + t];
          total++;
          if (is_deleted_[target] || segment_of_[target] != s)
          {
            stale++;
          }
        }
      }
    }
    return {stale, total};
  }

  size_t live_count() const { return num_inserted_ - num_deleted_; }
  size_t size() const { return num_inserted_; }
  size_t num_segments() const { return num_segments_; }
  const std::vector<size_t>& segment_sizes() const { return segment_sizes_; }
  const std::vector<int64_t>& segment_bounds() const { return segment_bounds_; }
  const std::vector<RebalanceEvent>& rebalance_log() const
  {
    return rebalance_log_;
  }
  void set_ef(size_t v) { search_ef_ = v; }
  void set_activated_links(size_t v) { search_activated_links_ = v; }
  void set_nprobe(size_t v) { search_nprobe_ = v; }
  void set_search_strategy(SearchStrategy v) { search_strategy_ = v; }
  void set_auto_rebalance_ratio(double v) { auto_rebalance_ratio_ = v; }
  void set_repair_nprobe(size_t v)
  {
    repair_nprobe_ = std::min(v, clusters_per_segment_);
  }

 private:
  // ------------------------------------------------------- search strategies
  // SearchStrategy::IvfScan: scan the search_nprobe_ nearest clusters of every
  // covered segment.
  void SearchIvfScan(const float* query, int64_t lo, int64_t hi, size_t k,
                     unsigned first_segment, unsigned last_segment,
                     std::vector<std::pair<float, size_t>>& out) const
  {
    static thread_local std::vector<DistanceID> nearest_clusters;
    std::priority_queue<DistanceID> results;  // max-heap: worst on top
    for (auto curr_s = first_segment; curr_s <= last_segment; curr_s++)
    {
      // With a shared codebook the nearest clusters are the same for
      // every segment, so compute them once.
      if (HasPerSegmentCentroids() || curr_s == first_segment)
      {
        NearestCentroids(query, GetCodebook(curr_s),
                         std::min(search_nprobe_, clusters_per_segment_),
                         nearest_clusters);
      }
      for (auto& cluster : nearest_clusters)
      {
        for (ID node : GetInvertedList(curr_s, cluster.second))
        {
          if (attribute_[node] < lo || attribute_[node] > hi)
          {
            // if the attribute of the node is not in the range, we skip over it
            continue;
          }
          const float dist = CalculateDistance(query, GetVector(node));
          // `results` holds the k closest vectors seen so far. Its top is the
          // farthest of them, i.e. the one to beat.
          if (results.size() < k)
          {
            // fewer than k found yet: every in-range vector is kept
            results.emplace(dist, node);
          }
          else if (dist < results.top().first)
          {
            // already k: this vector is closer than the farthest one kept,
            // so it takes its place
            results.pop();
            results.emplace(dist, node);
          }
        }
      }
    }
    EmitResults(results, k, out);
  }

  // SearchStrategy::Graph: best-first search over the link lists of the covered
  // segments, seeded from the nearest clusters (IVF replaces the hierarchy).
  void SearchGraph(const float* query, int64_t lo, int64_t hi, size_t k,
                   unsigned first_segment, unsigned last_segment,
                   std::vector<std::pair<float, size_t>>& out) const
  {
    // S'
    const size_t segments_covered = last_segment - first_segment + 1;
    static thread_local std::vector<DistanceID> nearest_clusters;
    // visited[u] == visit_tag means u was already seen by this query; bumping
    // the tag clears the set in O(1).
    static thread_local std::vector<uint32_t> visited;
    static thread_local uint32_t visit_tag = 0;
    if (visited.size() < capacity_)
    {
      visited.assign(capacity_, 0);
    }
    if (++visit_tag == 0)
    {
      std::fill(visited.begin(), visited.end(), 0);
      visit_tag = 1;
    }

    const size_t ef = std::max(search_ef_, k);
    std::priority_queue<DistanceID> results;  // max-heap: worst on top
    std::priority_queue<DistanceID, std::vector<DistanceID>,
                        std::greater<DistanceID>>
        frontier;  // min-heap: closest unexpanded node on top
    float worst_result_dist = std::numeric_limits<float>::max();
    const auto & visit        = [&](ID node) {
      if (visited[node] == visit_tag)
      {
        return;
      }
      visited[node] = visit_tag;
      float dist    = CalculateDistance(query, GetVector(node));
      if (results.size() < ef || worst_result_dist > dist)
      {
        frontier.emplace(dist, node);
        if (!is_deleted_[node] && attribute_[node] >= lo &&
            attribute_[node] <= hi)
        {
          results.emplace(dist, node);
          if (results.size() > ef)
          {
            results.pop();
          }
        }
        if (!results.empty())
        {
          worst_result_dist = results.top().first;
        }
      }
    };

    // Entry points: a few members of the nearest clusters in each covered
    // segment.
    const size_t seeds_per_segment =
        std::max<size_t>(2, kSearchSeedBudget / segments_covered);
    size_t total_seeded    = 0;
    size_t clusters_to_try = std::min<size_t>(4, clusters_per_segment_);
    while (true)
    {
      for (unsigned s = first_segment; s <= last_segment; s++)
      {
        if (HasPerSegmentCentroids() || s == first_segment)
        {
          NearestCentroids(query, GetCodebook(s), clusters_to_try,
                           nearest_clusters);
        }
        size_t seeded = 0;
        for (auto& cluster : nearest_clusters)
        {
          if (seeded >= seeds_per_segment)
          {
            break;
          }
          const auto& members = GetInvertedList(s, cluster.second);
          size_t take = std::min(seeds_per_segment - seeded, members.size());
          for (size_t t = 0; t < take; t++)
          {
            visit(members[t]);
          }
          seeded += take;
        }
        total_seeded += seeded;
      }
      if (total_seeded > 0 || clusters_to_try >= clusters_per_segment_)
      {
        break;
      }
      // rare: nothing near the query in these segments, try every cluster
      clusters_to_try = clusters_per_segment_;
    }

    // Same activated-links budget as HSIG's base layer, split across segments.
    const size_t links_per_segment =
        std::max<size_t>(1, search_activated_links_ / segments_covered) * 2;
    while (!frontier.empty())
    {
      DistanceID current = frontier.top();
      if (current.first > worst_result_dist && results.size() == ef)
      {
        break;
      }
      frontier.pop();
      for (unsigned s = first_segment; s <= last_segment; s++)
      {
        const ID* links = GetLinks(current.second, s);
        size_t take     = std::min<size_t>(links[0], links_per_segment);
        for (size_t t = 0; t < take; t++)
        {
          visit(links[1 + t]);
        }
      }
    }
    EmitResults(results, k, out);
  }

  // must be a power of two
  static const size_t kNumLockStripes = 65536;
  // Entry points for the graph walk, split across the covered segments.
  // SearchStrategy::Graph only: SearchIvfScan does not use seeds.
  static const size_t kSearchSeedBudget = 32;

  inline float CalculateDistance(const float* a, const float* b) const
  {
    return distance_func_(a, b, distance_func_param_);
  }
  inline const float* GetVector(ID node) const
  {
    return &vectors_[node * dim_];
  }

  // Link list of `node` for `segment`: [count, neighbour_0, ...].
  inline ID* GetLinks(ID node, size_t segment)
  {
    return &neighbor_links_[(node * num_segments_ + segment) *
                            link_list_stride_];
  }
  inline const ID* GetLinks(ID node, size_t segment) const
  {
    return &neighbor_links_[(node * num_segments_ + segment) *
                            link_list_stride_];
  }

  inline std::vector<ID>& GetInvertedList(size_t segment, size_t cluster)
  {
    return inverted_lists_[segment * clusters_per_segment_ + cluster];
  }
  inline const std::vector<ID>& GetInvertedList(size_t segment,
                                                size_t cluster) const
  {
    return inverted_lists_[segment * clusters_per_segment_ + cluster];
  }

  inline const float* GetCentroid(size_t codebook, size_t cluster) const
  {
    return &centroids_[(codebook * clusters_per_segment_ + cluster) * dim_];
  }
  inline float* GetCentroid(size_t codebook, size_t cluster)
  {
    return &centroids_[(codebook * clusters_per_segment_ + cluster) * dim_];
  }

  inline std::mutex& GetLock(ID node)
  {
    return node_locks_[node & (kNumLockStripes - 1)];
  }

  unsigned GetSegmentForAttribute(int64_t attribute) const
  {
    return (unsigned)(std::upper_bound(segment_bounds_.begin() + 1,
                                       segment_bounds_.begin() + num_segments_,
                                       attribute) -
                      segment_bounds_.begin() - 1);
  }

  // True when every segment has its own codebook.
  inline bool HasPerSegmentCentroids() const
  {
    return centroid_mode_ == CentroidMode::PerSegment;
  }

  // Index of the codebook used by `segment`.
  inline size_t GetCodebook(size_t segment) const
  {
    return HasPerSegmentCentroids() ? segment : 0;
  }

  ID NearestCentroid(const float* query, unsigned segment) const
  {
    const size_t codebook = GetCodebook(segment);
    ID best               = 0;
    float best_dist       = std::numeric_limits<float>::max();
    for (size_t c = 0; c < clusters_per_segment_; c++)
    {
      float dist = CalculateDistance(query, GetCentroid(codebook, c));
      if (dist < best_dist)
      {
        best_dist = dist;
        best      = c;
      }
    }
    return best;
  }

  // Finds the `nprobe` centroids of `codebook` closest to `query`: the
  // "which clusters to look in" step of IVF.
  //
  // Brute force: measures `query` against all K centroids of the codebook,
  // then keeps the closest `nprobe` (all K if nprobe >= K).
  //
  // query:    a vector of dim_ floats; a search query, or a stored vector
  //           at build and repair time
  // codebook: which codebook to measure against, see GetCodebook()
  // out:      overwritten with (distance, cluster) pairs, nearest first.
  //           `cluster` is the index within the codebook, as taken by
  //           GetInvertedList(segment, cluster).
  //
  // Purely geometric: knows nothing about attributes or the query range.
  void NearestCentroids(const float* query, size_t codebook, size_t nprobe,
                        std::vector<DistanceID>& out) const
  {
    out.resize(clusters_per_segment_);
    for (size_t c = 0; c < clusters_per_segment_; c++)
    {
      out[c] =
          DistanceID(CalculateDistance(query, GetCentroid(codebook, c)), c);
    }
    if (nprobe < clusters_per_segment_)
    {
      std::partial_sort(out.begin(), out.begin() + nprobe, out.end());
      out.resize(nprobe);
    }
    else
    {
      std::sort(out.begin(), out.end());
    }
  }

  // Lloyd iterations on the segment's current members, warm-started from its
  // old centroids, then rebuild its inverted lists. Links are untouched:
  // they do not depend on the clustering.
  void Retrain(unsigned segment, int threads)
  {
    std::vector<ID> members;
    for (size_t c = 0; c < clusters_per_segment_; c++)
    {
      const auto& list = GetInvertedList(segment, c);
      members.insert(members.end(), list.begin(), list.end());
    }
    if (members.empty())
    {
      return;
    }

    const size_t codebook = GetCodebook(segment);
    const size_t sample_step =
        std::max<size_t>(1, members.size() / (64 * clusters_per_segment_));
    std::vector<ID> assignment(members.size());
    for (int iteration = 0; iteration < 5; iteration++)
    {
      ParallelFor(members.size() / sample_step, threads,
                  [&](size_t i)
                  {
                    size_t m = i * sample_step;
                    assignment[m] =
                        NearestCentroid(GetVector(members[m]), segment);
                  });
      std::vector<double> sum(clusters_per_segment_ * dim_, 0.0);
      std::vector<size_t> cluster_size(clusters_per_segment_, 0);
      for (size_t m = 0; m + sample_step <= members.size(); m += sample_step)
      {
        const float* x = GetVector(members[m]);
        double* row    = &sum[assignment[m] * dim_];
        for (size_t d = 0; d < dim_; d++)
        {
          row[d] += x[d];
        }
        cluster_size[assignment[m]]++;
      }
      for (size_t c = 0; c < clusters_per_segment_; c++)
      {
        if (cluster_size[c])
        {
          float* centroid = GetCentroid(codebook, c);
          for (size_t d = 0; d < dim_; d++)
          {
            centroid[d] = (float)(sum[c * dim_ + d] / cluster_size[c]);
          }
        }
      }
    }

    ParallelFor(
        members.size(), threads, [&](size_t i)
        { assignment[i] = NearestCentroid(GetVector(members[i]), segment); });
    for (size_t c = 0; c < clusters_per_segment_; c++)
    {
      GetInvertedList(segment, c).clear();
    }
    for (size_t i = 0; i < members.size(); i++)
    {
      cluster_of_[members[i]] = assignment[i];
      AddToInvertedList(segment, members[i]);
    }
  }

  // Removal swaps with the last element, so each node remembers its position
  // in its inverted list.
  void AddToInvertedList(unsigned segment, ID node)
  {
    auto& list              = GetInvertedList(segment, cluster_of_[node]);
    position_in_list_[node] = (ID)list.size();
    list.push_back(node);
  }

  void RemoveFromInvertedList(unsigned segment, ID node)
  {
    auto& list                   = GetInvertedList(segment, cluster_of_[node]);
    ID pos                       = position_in_list_[node];
    list[pos]                    = list.back();
    position_in_list_[list[pos]] = pos;
    list.pop_back();
  }

  // HNSW's diversity heuristic. `candidates` is sorted by distance to the base
  // node; a candidate is kept only if it is closer to the base than to every
  // neighbour already kept.
  void Diversify(std::vector<DistanceID>& candidates, size_t limit) const
  {
    std::vector<DistanceID> kept;
    kept.reserve(limit);
    for (auto& candidate : candidates)
    {
      if (kept.size() >= limit)
      {
        break;
      }
      bool diverse = true;
      for (auto& k : kept)
      {
        if (CalculateDistance(GetVector(k.second),
                              GetVector(candidate.second)) < candidate.first)
        {
          diverse = false;
          break;
        }
      }
      if (diverse)
      {
        kept.push_back(candidate);
      }
    }
    candidates.swap(kept);
  }

  // Appends every out-neighbour of `node`, across all segments.
  void CollectOutLinks(ID node, std::vector<ID>& out)
  {
    std::lock_guard<std::mutex> guard(GetLock(node));
    for (size_t s = 0; s < num_segments_; s++)
    {
      const ID* links = GetLinks(node, s);
      out.insert(out.end(), links + 1, links + 1 + links[0]);
    }
  }

  // Insert `target` into node's list for `segment`, keeping it sorted by
  // distance; diversify once the list is full. Caller holds LockFor(node).
  bool AddLinkLocked(ID node, size_t segment, ID target)
  {
    ID* links = GetLinks(node, segment);
    ID count  = links[0];
    for (ID t = 0; t < count; t++)
    {
      if (links[1 + t] == target)
      {
        return false;
      }
    }
    std::vector<DistanceID> sorted;
    sorted.reserve(count + 1);
    sorted.emplace_back(CalculateDistance(GetVector(node), GetVector(target)),
                        target);
    for (ID t = 0; t < count; t++)
    {
      sorted.emplace_back(
          CalculateDistance(GetVector(node), GetVector(links[1 + t])),
          links[1 + t]);
    }
    std::sort(sorted.begin(), sorted.end());
    if (count >= max_links_per_segment_)
    {
      Diversify(sorted, max_links_per_segment_);
    }
    links[0] = (ID)sorted.size();
    for (size_t t = 0; t < sorted.size(); t++)
    {
      links[1 + t] = sorted[t].second;
    }
    return true;
  }

  // Caller holds LockFor(node).
  bool RemoveLinkLocked(ID node, size_t segment, ID target)
  {
    ID* links = GetLinks(node, segment);
    ID count  = links[0];
    for (ID t = 0; t < count; t++)
    {
      if (links[1 + t] == target)
      {
        for (ID r = t; r + 1 < count; r++)
        {
          links[1 + r] = links[2 + r];
        }
        links[0] = count - 1;
        return true;
      }
    }
    return false;
  }

  // `node` left from_segment (and, if to_segment >= 0, joined to_segment).
  // Every node that lists it under from_segment must drop it / re-file it.
  // In-neighbours are close to `node`, so look at its own out-links and at
  // the members of the clusters nearest to it -- no reverse index, no full
  // scan. Used for single deletes; approximate (search skips any link it
  // misses, and the next rebalance sweep removes it).
  void RepairInEdges(ID node, unsigned from_segment, int to_segment)
  {
    std::vector<ID> suspects;
    CollectOutLinks(node, suspects);
    if (repair_nprobe_ > 0)
    {
      std::vector<DistanceID> nearest;
      for (size_t s = 0; s < num_segments_; s++)
      {
        if (HasPerSegmentCentroids() || s == 0)
        {
          NearestCentroids(GetVector(node), GetCodebook(s), repair_nprobe_,
                           nearest);
        }
        for (auto& cluster : nearest)
        {
          const auto& members = GetInvertedList(s, cluster.second);
          suspects.insert(suspects.end(), members.begin(), members.end());
        }
      }
    }
    std::sort(suspects.begin(), suspects.end());
    suspects.erase(std::unique(suspects.begin(), suspects.end()),
                   suspects.end());
    for (ID suspect : suspects)
    {
      if (suspect == node)
      {
        continue;
      }
      std::lock_guard<std::mutex> guard(GetLock(suspect));
      if (RemoveLinkLocked(suspect, from_segment, node) && to_segment >= 0)
      {
        AddLinkLocked(suspect, to_segment, node);
      }
    }
  }

  // Drop links to deleted nodes, and move links whose target changed segment
  // into the list for the target's current segment.
  void RefileLinks(ID node)
  {
    if (is_deleted_[node])
    {
      return;
    }
    std::vector<ID> misplaced;
    for (size_t s = 0; s < num_segments_; s++)
    {
      ID* links = GetLinks(node, s);
      ID count = links[0], kept = 0;
      for (ID t = 0; t < count; t++)
      {
        ID target = links[1 + t];
        if (is_deleted_[target])
        {
          continue;
        }
        if (segment_of_[target] != s)
        {
          misplaced.push_back(target);
          continue;
        }
        links[1 + kept++] = target;
      }
      links[0] = kept;
    }
    for (ID target : misplaced)
    {
      AddLinkLocked(node, segment_of_[target], target);
    }
  }

  // Drain the max-heap into `out` as (distance, label), nearest first.
  void EmitResults(std::priority_queue<DistanceID>& results, size_t k,
                   std::vector<std::pair<float, size_t>>& out) const
  {
    while (results.size() > k)
    {
      results.pop();
    }
    out.resize(results.size());
    for (size_t i = out.size(); i-- > 0;)
    {
      out[i] = {results.top().first, label_of_[results.top().second]};
      results.pop();
    }
  }

  template <class F>
  static void ParallelFor(size_t count, int threads, F fn)
  {
    if (threads <= 1 || count < 64)
    {
      for (size_t i = 0; i < count; i++)
      {
        fn(i);
      }
      return;
    }
    std::atomic<size_t> next(0);
    const size_t chunk = 16;
    std::vector<std::thread> workers;
    for (int t = 0; t < threads; t++)
    {
      workers.emplace_back(
          [&]
          {
            while (true)
            {
              size_t begin = next.fetch_add(chunk);
              if (begin >= count)
              {
                break;
              }
              size_t end = std::min(count, begin + chunk);
              for (size_t i = begin; i < end; i++)
              {
                fn(i);
              }
            }
          });
    }
    for (auto& w : workers)
    {
      w.join();
    }
  }

  // ---- distance
  // hannlib's L2 distance that we use
  hannlib::L2Space space_;
  // pointer to hannlib's L2 distance function. We don't define it here, we
  // just use it as is from hannlib.
  hannlib::DISTFUNC<float> distance_func_;
  // the argument that function takes (the dimension)
  void* distance_func_param_;

  // ---- shape, fixed at construction
  // vector's dimensionality
  const size_t dim_;
  // max nodes ever inserted (ids not reused)
  // this is comparable to `max_elements` in hnswlib in the HSIG code
  // so the two indexes are comparable
  const size_t capacity_;
  // B
  const size_t num_segments_;
  // C: 1 for Shared, B for PerSegment
  const size_t num_codebooks_;
  // number of centroids in k-means clusters
  const size_t clusters_per_segment_;
  // M: forward links per segment at insert
  const size_t max_neighbors_;
  // 2M: cap once reverse links arrive
  const size_t max_links_per_segment_;
  // 1 + 2M: count slot + neighbour slots
  const size_t link_list_stride_;
  // candidates kept before diversifying
  const size_t ef_construction_;
  // clusters scanned per segment at insert
  const size_t build_nprobe_;
  // shared or per-segment centroids
  const CentroidMode centroid_mode_;

  // ---- counters
  // node ids handed out, deleted ones included
  size_t num_inserted_ = 0;
  // nodes deleted so far
  size_t num_deleted_ = 0;
  // per segment
  std::vector<size_t> moved_in_since_retrain_;

  // ---- tunables
  // result candidates kept during graph search
  size_t search_ef_ = 10;
  // links followed per expanded node, split over active segments
  size_t search_activated_links_ = 16;
  // clusters scanned per segment by the IVF scan strategy
  size_t search_nprobe_ = 8;
  // clusters checked for in-edges when a node is deleted
  size_t repair_nprobe_           = 4;
  SearchStrategy search_strategy_ = SearchStrategy::Graph;
  // rebalance when the largest segment > ratio * mean size; 0 = never
  double auto_rebalance_ratio_ = 0.0;

  // ---- per-node data, indexed by node id
  // capacity x dim
  std::vector<float> vectors_;
  // capacity x B x (1 + 2M): per-segment kNN graph (the SIG part)
  std::vector<ID> neighbor_links_;
  // attribute value of each node
  std::vector<int64_t> attribute_;
  // user label of each node
  std::vector<size_t> label_of_;
  // cluster within the node's segment
  std::vector<ID> cluster_of_;
  // index inside its inverted list
  std::vector<ID> position_in_list_;
  // segment each node lives in
  std::vector<uint8_t> segment_of_;
  // 1 if the node was deleted
  std::vector<uint8_t> is_deleted_;

  // ---- segments and clusters
  // B + 1 edges
  std::vector<int64_t> segment_bounds_;
  // live nodes per segment
  std::vector<size_t> segment_sizes_;
  // C x K x dim
  std::vector<float> centroids_;
  // B x K: node ids per (segment, cluster)
  std::vector<std::vector<ID>> inverted_lists_;

  // ---- lookup
  // live nodes sorted by (attribute, node id); used for quantile bounds
  std::vector<std::pair<int64_t, ID>> sorted_by_attribute_;
  // user label -> node id, live nodes only
  std::unordered_map<size_t, ID> id_of_label_;

  // striped by node id
  std::vector<std::mutex> node_locks_;
  // one entry per rebalance
  std::vector<RebalanceEvent> rebalance_log_;
};
}  // namespace ivfhsig
