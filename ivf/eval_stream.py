"""
Streaming evaluation on SIFT: build on a prefix, then insert in increasing attribute order.

Arms (same vectors, attributes, queries, exact ground truth over the live set):
  ivf_seg    : IVF-HSIG, one IVF (own centroids) per segment, rebalanced by moving boundary vectors
  ivf        : same, but one centroid set shared by all segments
  ivf_nobal  : IVF-HSIG, boundaries never move (ablation: open-ended last segment)
  baseline   : original UNIFY/HSIG, oracle ranges, one-shot build (final state only)
  rotate     : HSIG fork with staging + merge (optional, slow to build)

Run from anywhere:  python ivf/eval_stream.py --tag sift500k
"""
import argparse, json, os, sys
import numpy as np, h5py
from time import perf_counter as pc
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, os.path.join(ROOT, "rotating"), ROOT]
import hannlib, hannlib_rot, ivf_hsig

p = argparse.ArgumentParser()
p.add_argument("--data", default="/home/research/data/ann/sift-128-euclidean.hdf5")
p.add_argument("--n0", type=int, default=100000); p.add_argument("--n", type=int, default=500000)
p.add_argument("--batch", type=int, default=2000); p.add_argument("--ckpt", type=int, default=20000)
p.add_argument("--nq", type=int, default=500); p.add_argument("--k", type=int, default=10)
p.add_argument("--B", type=int, default=8); p.add_argument("--M", type=int, default=16)
p.add_argument("--efC", type=int, default=500); p.add_argument("--al", type=int, default=16)
p.add_argument("--ef", type=int, default=100); p.add_argument("--threads", type=int, default=10)
p.add_argument("--K", type=int, default=1024); p.add_argument("--nprobe_build", type=int, default=16)
p.add_argument("--Kseg", type=int, default=128); p.add_argument("--nprobe_build_seg", type=int, default=2)
p.add_argument("--ivf_efC", type=int, default=200); p.add_argument("--balance", type=float, default=1.25)
p.add_argument("--repair_nprobe", type=int, default=4); p.add_argument("--delete_frac", type=float, default=0.1)
p.add_argument("--arms", nargs="+", default=["ivf_seg", "ivf", "baseline"])
p.add_argument("--ef_list", type=int, nargs="+", default=[10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 600, 800])
p.add_argument("--nprobe_list", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64, 128])
p.add_argument("--reps", type=int, default=3); p.add_argument("--tag", default="run")
a = p.parse_args(); OUT = f"{HERE}/results/stream_{a.tag}.json"

with h5py.File(a.data, "r") as f:
    X = np.ascontiguousarray(f["train"][:a.n], dtype="float32"); Q = np.array(f["test"][:a.nq], dtype="float32")
N = len(X); attrs = np.arange(N, dtype="int64"); xn = (X ** 2).sum(1)

def slot_ranges(scalars, B):                       # == benchmark/code/utils.py
    step = 100.0 / B; vals = np.percentile(scalars, [np.round(step * i) for i in range(1, B)])
    sr = np.zeros((B, 2), dtype="int64")
    for i in range(B):
        sr[i, 0] = scalars.min() if i == 0 else vals[i - 1]; sr[i, 1] = scalars.max() if i == B - 1 else vals[i]
    return sr

def kmeans(P, K, iters=10, seed=0):                 # centroids are trained on the build prefix only
    rs = np.random.RandomState(seed); C = P[rs.choice(len(P), K, replace=False)].copy(); pn = (P ** 2).sum(1)
    for _ in range(iters):
        asg = np.argmin((C ** 2).sum(1)[None, :] - 2.0 * (P @ C.T), 1)
        for c in range(K):
            m = asg == c
            C[c] = P[m].mean(0) if m.any() else P[rs.randint(len(P))]
    return np.ascontiguousarray(C, dtype="float32")

def make_queries(n, seed, dead=None):               # preprocessing.py protocol on the live range [0,n)
    rs = np.random.RandomState(seed); start = rs.randint(0, n, a.nq); size = rs.randint(int(np.ceil(n * 0.05)), n, a.nq)
    ranges = np.stack([start, start + size], 1).astype("int64"); gt = np.full((a.nq, a.k), -1, dtype="int64"); kk = np.zeros(a.nq, int)
    for i in range(a.nq):
        lo, hi = int(ranges[i, 0]), min(n - 1, int(ranges[i, 1]))
        d = xn[lo:hi + 1] - 2.0 * (X[lo:hi + 1] @ Q[i])
        if dead is not None: d[dead[lo:hi + 1]] = np.inf
        m = min(a.k, int(np.isfinite(d).sum())); top = np.argpartition(d, m - 1)[:m]; gt[i, :m] = lo + top; kk[i] = m
    return ranges, gt, kk

def measure(ix, ranges, gt, kk, ef=None, nprobe=None):
    if nprobe is None: ix.set_ef(ef); ix.set_al(a.al); ix.set_search_strategy(0)
    else: ix.set_nprobe(nprobe); ix.set_search_strategy(1)
    nq = len(ranges); lat = np.empty(nq); hit = 0
    for i in range(nq):
        t0 = pc(); I, _ = ix.hybrid_query(Q[i], ranges[i], a.k); lat[i] = (pc() - t0) * 1e3
        hit += len(set(np.asarray(I).tolist()) & set(gt[i, :kk[i]].tolist()))
    return hit / kk[:nq].sum(), lat

ckpts = sorted(set(list(range(a.n0, N, a.ckpt)) + [N])); qcache = {n: make_queries(n, 100 + j) for j, n in enumerate(ckpts)}
t = pc(); rs = np.random.RandomState(1); cents = kmeans(X[rs.choice(a.n0, min(a.n0, 50 * a.K), replace=False)], a.K); kmeans_s = pc() - t
sr0 = slot_ranges(attrs[:a.n0], a.B); t = pc()
cents_seg = np.stack([kmeans(X[int(sr0[j, 0]):(a.n0 if j == a.B - 1 else int(sr0[j, 1]))], a.Kseg, seed=j) for j in range(a.B)]); kmeans_seg_s = pc() - t
print(f"k-means: shared K={a.K} in {kmeans_s:.1f}s; per-segment {a.B} x K={a.Kseg} in {kmeans_seg_s:.1f}s (build prefix only)", flush=True)
built, series, meta = {}, {}, {}
def dump(**extra): json.dump(dict(config=vars(a), kmeans_s=kmeans_s, series=series, meta=meta, **extra), open(OUT, "w"))

for arm in a.arms:
    sr = slot_ranges(attrs if arm == "baseline" else attrs[:a.n0], a.B)
    if arm.startswith("ivf"):
        ix = ivf_hsig.HybridIndex(space="l2", dim=X.shape[1])
        seg = arm == "ivf_seg"
        ix.init_index(slot_ranges=sr, max_elements=N, centroids=cents_seg if seg else cents, M=a.M, ef_construction=a.ivf_efC,
                      nprobe_build=a.nprobe_build_seg if seg else a.nprobe_build)
        ix.set_repair_nprobe(1 if seg else a.repair_nprobe); ix.set_auto_balance(0.0 if arm == "ivf_nobal" else a.balance)
    else:
        ix = (hannlib_rot if arm == "rotate" else hannlib).HybridIndex(space="l2", dim=X.shape[1])
        ix.init_index(slot_ranges=sr, max_elements=N, ef_construction=a.efC, M=a.M)
        if arm == "rotate": ix.set_auto_rotate(1.0)
    rows, batches = [], []
    def checkpoint(n):
        ix.set_num_threads(1); ranges, gt, kk = qcache[n]; measure(ix, ranges[:50], gt[:50], kk[:50], a.ef)
        rec, lat = measure(ix, ranges, gt, kk, a.ef)
        occ = list(ix.get_slot_counts()) if arm != "baseline" else None
        rows.append(dict(n=n, recall=rec, mean_ms=float(lat.mean()), p50_ms=float(np.percentile(lat, 50)), p99_ms=float(np.percentile(lat, 99)),
                         max_ms=float(lat.max()), occ=occ, skew=float(max(occ) / (n / a.B)) if occ else None))
        print(f"[{arm:9s}] n={n:7d} recall={rec:.4f} q_mean={lat.mean():.3f}ms p99={np.percentile(lat,99):.3f}ms skew={rows[-1]['skew']}", flush=True)
        ix.set_num_threads(a.threads)
    ix.set_num_threads(a.threads)
    if arm == "baseline":
        t = pc(); ix.add_items(X, attrs, np.arange(N)); build_s = pc() - t; checkpoint(N)
    else:
        t = pc(); ix.add_items(X[:a.n0], attrs[:a.n0], np.arange(a.n0)); build_s = pc() - t; batches.append(dict(n=a.n0, size=a.n0, s=build_s)); checkpoint(a.n0)
        for s in range(a.n0, N, a.batch):
            e = min(s + a.batch, N); t = pc(); ix.add_items(X[s:e], attrs[s:e], np.arange(s, e)); dt = pc() - t; build_s += dt
            batches.append(dict(n=e, size=e - s, s=dt))
            if e in qcache: checkpoint(e)
    ix.set_num_threads(1); built[arm] = ix; series[arm] = rows; meta[arm] = dict(build_s=build_s, batches=batches)
    if arm.startswith("ivf"):
        st, tot = ix.count_stale(); meta[arm].update(rebalance_log=[dict(d) for d in ix.get_rebalance_log()], stale_links=st, total_links=tot)
        print(f"[{arm:9s}] stale links {st}/{tot} = {100*st/max(tot,1):.2f}%", flush=True)
    if arm == "rotate": meta[arm]["rotation_log"] = [dict(d) for d in ix.get_rotation_log()]
    print(f"[{arm:9s}] total insert time {build_s:.1f}s", flush=True); dump()

# ---- final interleaved sweep on the final state ----
ranges, gt, kk = qcache[N]
cfgs = [(m, "graph", ef) for m in built for ef in a.ef_list] + [(m, "flat", npb) for m in built if m.startswith("ivf") for npb in a.nprobe_list]
acc = {c: [] for c in cfgs}; recs = {}
for r in range(a.reps):
    for c in cfgs:
        rec, lat = measure(built[c[0]], ranges, gt, kk, ef=c[2]) if c[1] == "graph" else measure(built[c[0]], ranges, gt, kk, nprobe=c[2])
        acc[c].append(lat.mean()); recs[c] = rec
sweep = [dict(arm=c[0], mode=c[1], param=c[2], recall=recs[c], qps=float(1000 / np.median(acc[c])), mean_ms=float(np.median(acc[c])),
              spread_pct=float((max(acc[c]) - min(acc[c])) / np.median(acc[c]) * 100)) for c in cfgs]
dump(sweep=sweep)
print("\narm        mode   param   recall      QPS  spread")
for r in sweep: print(f"{r['arm']:10s} {r['mode']:5s} {r['param']:6d} {r['recall']:8.4f} {r['qps']:8.1f} {r['spread_pct']:6.1f}%")

# ---- deletions: remove a random fraction, check recall against exact ground truth without them ----
dele = {}
darm = next((m for m in ("ivf_seg", "ivf") if m in built), None)
if darm and a.delete_frac > 0:
    ix = built[darm]; rs = np.random.RandomState(7); gone = np.sort(rs.choice(N, int(N * a.delete_frac), replace=False)); dead = np.zeros(N, bool); dead[gone] = True
    ix.set_num_threads(a.threads); t = pc(); ix.delete_items(gone); del_s = pc() - t; ix.set_num_threads(1)
    r2, g2, k2 = make_queries(N, 999, dead); st, tot = ix.count_stale()
    leak = sum(int(dead[np.asarray(ix.hybrid_query(Q[i], r2[i], a.k)[0], dtype=int)].sum()) for i in range(a.nq))
    dele = dict(deleted=len(gone), seconds=del_s, us_per_delete=del_s / len(gone) * 1e6, stale_links=st, total_links=tot, deleted_returned=leak,
                recall_after={ef: measure(ix, r2, g2, k2, ef)[0] for ef in (50, 100, 200, 400)})
    print(f"\ndeleted {len(gone)} vectors in {del_s:.2f}s ({dele['us_per_delete']:.0f} us each); deleted ids returned by queries: {leak}")
    print("recall after deletion:", {k: round(v, 4) for k, v in dele["recall_after"].items()}, f"| stale links {100*st/tot:.2f}%")
dump(sweep=sweep, deletion=dele)
for m in meta:
    lg = meta[m].get("rebalance_log")
    if lg:
        s = np.array([e["seconds"] for e in lg]); mv = sum(e["moves"] for e in lg)
        print(f"[{m}] rebalances={len(lg)} retrains={sum(e['retrains'] for e in lg)} moves={mv} ({mv/(N-a.n0):.2f} per insert) pause median={np.median(s)*1e3:.0f}ms max={s.max()*1e3:.0f}ms total={s.sum():.1f}s")
    b = np.array([x["s"] for x in meta[m]["batches"][1:]])
    if len(b): print(f"[{m}] insert batch ({a.batch}) median={np.median(b)*1e3:.0f}ms p99={np.percentile(b,99)*1e3:.0f}ms max={b.max()*1e3:.0f}ms")
print("saved ->", OUT)
