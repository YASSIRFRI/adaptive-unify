"""Is the shared per-node history log a problem for old snapshots?
One versioned graph over all N vectors. For several versions v: search "as of v" on the full
graph vs the same search on a fresh graph built from the first v+1 vectors only. Same seed, so
the two graphs are identical and any latency gap is the cost of reading history.
  python mvcc/exp_history.py glove|hub1|hub64 [N]"""
import json, os, sys
import numpy as np
from time import perf_counter as pc
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import mvcc_hnsw

kind = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else (500000 if kind == "glove" else 200000)
NQ, K, EF, M, EFC, REPS = 500, 10, 100, 16, 200, 5
FRACS = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 1.00]
rs = np.random.RandomState(0)
if kind == "glove":
    import h5py
    with h5py.File("/home/research/data/ann/glove-100-angular.hdf5", "r") as f:
        X = np.ascontiguousarray(f["train"][:N], dtype="float32"); Q = np.array(f["test"][:NQ], dtype="float32")
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12; Q /= np.linalg.norm(Q, axis=1, keepdims=True) + 1e-12
else:
    # adversarial stream: every new point is closer to a centre than all earlier ones, so each
    # insert selects that centre and evicts one of its neighbours -> the centre's log grows per insert
    C = 1 if kind == "hub1" else 64; D = 16
    cen = np.zeros((1, D), "float32") if C == 1 else (rs.randn(C, D) * 4).astype("float32")
    def cloud(n, radius, which):
        d = rs.randn(n, D); d /= np.linalg.norm(d, axis=1, keepdims=True)
        return (cen[which] + d * radius[:, None]).astype("float32")
    which = rs.randint(0, C, N); rad = np.exp(-5.0 * np.arange(N) / N)
    X = cloud(N, rad, which); X[:C] = cen
    Q = cloud(NQ, np.exp(-5.0 * rs.rand(NQ)), rs.randint(0, C, NQ))
ts = np.arange(N, dtype="int64"); ids = np.arange(N)

def build(n):
    ix = mvcc_hnsw.HybridIndex(space="l2", dim=X.shape[1]); ix.init_index(max_elements=n, M=M, ef_construction=EFC, min_block=n, scan_max=0)
    ix.set_num_threads(1); t = pc(); ix.add_items(X[:n], ts[:n], ids[:n]); ix.set_ef(EF); ix.set_plan(1); return ix, pc() - t

def run(ix, v):
    rng = np.array([0, v], dtype="int64"); out = [ix.hybrid_query(q, rng, K)[0].tolist() for q in Q[:50]]   # warm-up
    lat = []
    for _ in range(REPS):
        ix.hist_counters(True); ix.reset_stats(); t = pc(); out = [ix.hybrid_query(q, rng, K)[0].tolist() for q in Q]; lat.append((pc() - t) / NQ * 1e3)
    return float(np.median(lat)), out, ix.hist_counters(True), ix.get_stats()

full, tb = build(N); H = full.hist_lengths(0, 0).astype(np.int64); st = full.get_stats()
pct = {p: float(np.percentile(H, p)) for p in (50, 90, 99, 99.9)}
print(f"{kind}: N={N} dim={X.shape[1]} built in {tb:.0f}s; removed edges {st['removed_edges']:,}")
print(f"history length per node (layer 0): mean {H.mean():.1f}, median {pct[50]:.0f}, p90 {pct[90]:.0f}, p99 {pct[99]:.0f}, p99.9 {pct[99.9]:.0f}, max {H.max():,}"
      f"; nodes over 64: {(H > 64).mean() * 100:.2f}%, over 1024: {(H > 1024).sum()}", flush=True)
rows = []
print(" as of     n   snapshot ms   fresh ms   ratio   hops/q  slow nodes/q  log entries/q  used/q  same ids")
for fr in FRACS:
    n = max(1000, int(N * fr)); v = n - 1
    ls, outs, hc, s = run(full, v)
    if n < N: fresh, _ = build(n); lf, outf, _, _ = run(fresh, v); del fresh
    else: lf, outf = ls, outs
    gt_ok = sum(a == b for a, b in zip(outs, outf)) / NQ
    r = dict(frac=fr, n=n, snap_ms=ls, fresh_ms=lf, ratio=ls / lf, hops=s["hops"] / NQ, slow_nodes=hc["slow_nodes"] / NQ,
             scanned=hc["scanned"] / NQ, emitted=hc["emitted"] / NQ, same=gt_ok); rows.append(r)
    print(f"{fr*100:5.0f}% {n:7d} {ls:10.3f} {lf:10.3f} {r['ratio']:7.2f} {r['hops']:8.0f} {r['slow_nodes']:10.0f} {r['scanned']:14.0f} {r['emitted']:8.0f} {gt_ok*100:6.1f}%", flush=True)
os.makedirs(f"{HERE}/results", exist_ok=True)
json.dump(dict(kind=kind, N=N, hist=dict(mean=float(H.mean()), max=int(H.max()), pct=pct, over64=float((H > 64).mean())),
               top=np.sort(H)[::-1][:20].tolist(), rows=rows), open(f"{HERE}/results/history_{kind}.json", "w"))
