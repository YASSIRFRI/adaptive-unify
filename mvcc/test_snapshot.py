"""Snapshot exactness: the graph read "as of version v" after the full build must equal
the live graph saved right after insert v, and searches as of v must return the same ids.
  python mvcc/test_snapshot.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mvcc_hnsw

N, DIM, STEP, MINB, LAYERS = 20000, 32, 2500, 1024, 4
rs = np.random.RandomState(0); X = rs.randn(N, DIM).astype("float32"); Q = rs.randn(200, DIM).astype("float32")
ts = np.arange(N, dtype="int64") * 10          # timestamps with gaps
ix = mvcc_hnsw.HybridIndex(space="l2", dim=DIM); ix.init_index(max_elements=N, M=8, ef_construction=64, min_block=MINB, scan_max=0)
ix.set_num_threads(8); ix.set_ef(64)

def blocks():
    st = ix.get_stats(); return [(k, j) for k in range(st["levels"]) for j in range(st["blocks"][k])], st["block_sizes"]

saved, answers = {}, {}
for s in range(0, N, STEP):
    ix.add_items(X[s:s + STEP], ts[s:s + STEP], np.arange(s, s + STEP)); n = s + STEP
    bl, S = blocks()
    for k, j in bl:
        v = min(n, (j + 1) * S[k]) - j * S[k] - 1                     # local id of the block's newest node
        saved[(n, k, j)] = (v, [tuple(a.copy() for a in ix.dump_graph(k, j, L)) for L in range(LAYERS)], ix.entry_at(k, j))
    ix.set_plan(1)                                                     # top-level graph only
    answers[n] = [ix.hybrid_query(q, np.array([0, ts[n - 1]]), 10)[0].tolist() for q in Q]

bad = edges = 0
for (n, k, j), (v, layers, entry) in saved.items():
    for L, (off, nb) in enumerate(layers):
        off2, nb2 = ix.dump_graph(k, j, L, v); edges += len(nb)
        bad += not (np.array_equal(off, off2) and np.array_equal(nb, nb2))
    bad += tuple(ix.entry_at(k, j, v)) != tuple(entry)
print(f"graph snapshots: {len(saved)} (block, version) pairs, {edges:,} edges compared, {bad} mismatches")

diff = sum(ix.hybrid_query(q, np.array([0, ts[n - 1]]), 10)[0].tolist() != answers[n][i] for n in answers for i, q in enumerate(Q))
print(f"searches as of each checkpoint vs the answer given at that time: {diff} of {len(answers) * len(Q)} differ")

# strict inclusion and recall of the planner on random windows
ix.set_plan(0); ix.set_scan_max(256); ix.reset_stats(); hit = tot = out = 0
for i in range(400):
    a = rs.randint(0, N - 50); b = min(N - 1, a + rs.randint(50, N)); q = Q[i % len(Q)]
    I = ix.hybrid_query(q, np.array([ts[a], ts[b]]), 10)[0]; out += int(((I < a) | (I > b)).sum())
    gt = a + np.argsort(((X[a:b + 1] - q) ** 2).sum(1))[:10]; hit += len(set(I.tolist()) & set(gt.tolist())); tot += 10
st = ix.get_stats()
print(f"planner: recall@10 {hit / tot:.4f}, results outside the window: {out}, single {st['single']}, split {st['split']}, scans {st['scans']}")
print(f"memory: links {st['link_bytes'] / 1e6:.1f} MB, history {st['hist_bytes'] / 1e6:.1f} MB, removed edges {st['removed_edges']:,}, levels {st['levels']}")
sys.exit(1 if bad or diff or out else 0)
