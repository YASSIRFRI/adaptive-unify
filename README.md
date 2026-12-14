# Adaptive Temporal Partitioning for Range-Filtered Vector Search

COEN 6317 project (Polytechnique Montréal). The report is [`project.tex`](project.tex); the compiled version is `Final_Report_FRI_SALAMA.pdf`.

Range-filtered ANN indexes such as UNIFY (HSIG, PVLDB 2024) split the attribute domain into segments once, when the index is built. When the attribute is a timestamp, every new vector lands after the last cut. The new vectors then either can't be reached at all, or pile up in one segment where the index falls back to post-filtering. On a timestamp-ordered stream, recall@10 of the original HSIG drops below 0.2 on SIFT, GloVe and Deep.

This repository contains the original UNIFY code and three indexes that remove the frozen-cut assumption:

| Index | Directory | Idea |
|---|---|---|
| **IVF-SIG** | [`ivf/`](ivf) | Keeps one link list per segment but finds neighbours with an IVF scan instead of a graph search. Re-cuts the segments at the live quantiles when one grows past 1.25× the mean. |
| **Adaptive HSIG** | [`rotating/`](rotating) | A fork of UNIFY with an open-ended staging segment. When it fills, the staging segment is sealed and the two smallest adjacent segments are merged with `Select(N_a ∪ N_b, 2M)`, with no graph search. |
| **MV-HNSW** | [`mvcc/`](mvcc) | Versioned HNSW: each node keeps a log of the edges it lost, so the graph can be searched as of any past insert. Levels of blocks bound the lower end of a range. Requires timestamps in non-decreasing order. |

## Layout

```
hannlib/, python_bindings/   original UNIFY / HSIG (header-only C++, module `hannlib`)
ivf/                         IVF-SIG: ivf_hsig.h, bindings.cpp (module `ivf_hsig`), eval_stream.py
rotating/                    Adaptive HSIG (module `hannlib_rot`)
mvcc/                        MV-HNSW: mvcc_hnsw.h, bindings.cpp (module `mvcc_hnsw`),
                             test_snapshot.py, exp_history.py
iRangeGraph/                 iRangeGraph (authors' code) + tests/search_shared.cpp driver
experiments/                 insert_order.py, irg_compare.py, make_report_data.py, results/*.json
figdata/                     plot/table data read by project.tex (generated)
```

All modules expose the same `HybridIndex` interface (`init_index`, `add_items`, `hybrid_query`, `set_ef`) and share UNIFY's `L2Space` distance kernels.

## Build

Requirements: GCC with OpenMP, Python 3.12, `pybind11`, `numpy`, `h5py`, CMake (for iRangeGraph only).

```bash
(cd python_bindings && python3 setup.py build_ext --inplace)   # hannlib (UNIFY)
(cd ivf      && python3 setup.py build_ext --inplace)           # ivf_hsig
(cd rotating && python3 setup.py build_ext --inplace)           # hannlib_rot
(cd mvcc     && python3 setup.py build_ext --inplace)           # mvcc_hnsw
(cd iRangeGraph && mkdir -p build && cd build && cmake .. && make -j)   # optional
```

Check that MV-HNSW snapshots are exact. The test compares each past version against the saved live graph and should report 0 mismatches:

```bash
python3 mvcc/test_snapshot.py
```

## Datasets

The scripts read ANN-Benchmarks HDF5 files from `/home/research/data/ann/`. Edit the `DATA` dictionary in `experiments/insert_order.py` (and the path in `irg_compare.py` / `eval_stream.py`) to point elsewhere.

- `sift-128-euclidean.hdf5`
- `glove-100-angular.hdf5`
- `deep-image-96-angular.hdf5`

The attribute of vector *i* is its arrival rank, which models a timestamp. GloVe and Deep vectors are normalised and searched with L2.

## Reproducing the results

The workload: build on the first 100k vectors, then insert 400k in timestamp order in batches of 2,000. Every 50k inserts, run 500 queries whose ranges are 5–100% of the live data, and score them against exact ground truth.

```bash
# Table 1 / Figure 3: the four indexes on each dataset (~1 h per dataset on 12 cores)
A="hsig:incremental ivf:incremental merge:incremental mvcc:incremental"
python3 experiments/insert_order.py --dataset sift  --arms $A --tag sift500k_all
python3 experiments/insert_order.py --dataset glove --arms $A --tag glove500k_all
python3 experiments/insert_order.py --dataset deep  --arms $A --tag deep500k_all

# Table 2: SIFT ablations (one-shot HSIG, per-segment centroids, no rebalance, IVF scan, deletes)
python3 ivf/eval_stream.py --tag sift500k

# Figure 4: MV-HNSW vs iRangeGraph on SIFT-1M (iRangeGraph protocol)
python3 experiments/irg_compare.py --tag sift1m
python3 experiments/irg_compare.py --tag sift1m_noscan --work sift1m --stage mvcc --scan_max 0

# MV-HNSW history-log cost (Section 6)
python3 mvcc/exp_history.py glove
python3 mvcc/exp_history.py hub64

# Regenerate figdata/ and build the report
python3 experiments/make_report_data.py
latexmk -pdf project.tex
```

Every run writes its measurements as JSON under `experiments/results/` (or `ivf/results/`, `mvcc/results/`). `make_report_data.py` turns these into `figdata/`. Note that it currently reads the GloVe arms from `order_glove500k.json` and `order_glove500k_mvcc.json`; edit `SRC` at the top of the script if you name the runs differently.

## Main results (500k vectors, recall@10 at ef=100)

| | SIFT-128 | GloVe-100 | Deep-96 | Insert time for 400k vectors |
|---|---|---|---|---|
| HSIG (UNIFY) | 0.174 | 0.145 | 0.176 | 1,083–1,749 s |
| IVF-SIG | 0.985 | 0.853 | 0.982 | **121–145 s** |
| Adaptive HSIG | 0.989 | 0.875 | 0.986 | 1,243–1,745 s |
| MV-HNSW | **0.994** | **0.881** | **0.992** | 283–430 s |

- **MV-HNSW** has the best recall and throughput, and the lowest p99 latency. It never pauses for maintenance, but its link memory is 1.4–1.6× that of the segmented indexes.
- **IVF-SIG** ingests about 9× faster than the indexes that run a graph search for every insert.
- **Against iRangeGraph** on SIFT-1M, MV-HNSW is 1.2–1.8× faster at recall 0.99 on ranges covering ≥1/16 of the data. It is about even on narrow ranges.

## Original UNIFY

The UNIFY code and benchmark scripts (`benchmark/`, `README.hnsw.md`, `ALGO_PARAMS.md`) are kept unchanged from the original UNIFY release. To install the original module:

```bash
cd python_bindings && python setup.py install
```
