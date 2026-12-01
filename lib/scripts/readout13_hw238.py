"""Particle issue #3, phase II, constraint B on the balanced pairs: channels of 2, 3 or 8 layers (issue section 5.3).

With 13 channels and 60 layers the only multiset is 4 x 2 + 4 x 3 + 5 x 8 layers, so the feasible partitions are its
13! / (4! 4! 5!) = 90,090 orderings. On the train pairs (oracle of readout13_oracle.py):
1. Every ordering is evaluated (O, eta, W_var-f, W_shape), and the optimum is checked against a count-state DP over
   (layer, n2, n3, n8).
2. The distribution of eta over the feasible set is given. How many orderings lie within the bootstrap noise of the
   best is found with per-event costs: paired bootstrap of the difference to the best, 95 % interval containing 0.
3. The shortlist: the 10 best by O, the Pareto front of (O, W_var-f, W_shape) thinned to 5, and the issue's hardware
   baselines:
   - "front fine" 2,2,2,2,3,3,3,3,8,8,8,8,8;
   - its mirror "front coarse";
   - the feasible partitions closest in their cuts (L1) to the unconstrained oracle optimum and to the best partition
     of the frozen model so far.

    python lib/scripts/readout13_hw238.py [--set pp_k0.2] [--model-best 5,4,5,...]
Output: lib/readout/results/readout13/<set>/hw238/ (all_orderings.npz, shortlist.csv, checks.json, summary.md)
"""

import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE.parent))

from lib.pairgen import readout as ro  # noqa: E402
from lib.readout import partitions as pt  # noqa: E402
from readout13_oracle import RES, costs, pareto  # noqa: E402

L = 60
COUNTS = {2: 4, 3: 4, 8: 5}


def count_state_dp(W):
    """Minimum of sum W[a_c, a_c+1] over orderings of the multiset COUNTS (DP over layer and used counts)."""
    best = {(0, 0, 0, 0): 0.0}
    for _ in range(sum(COUNTS.values())):
        nxt = {}
        for (j, a, b, c), v in best.items():
            for w, (da, db, dc) in ((2, (1, 0, 0)), (3, (0, 1, 0)), (8, (0, 0, 1))):
                na, nb, nc = a + da, b + db, c + dc
                if na > COUNTS[2] or nb > COUNTS[3] or nc > COUNTS[8] or j + w > L:
                    continue
                key = (j + w, na, nb, nc)
                cand = v + W[j, j + w]
                if cand < nxt.get(key, np.inf):
                    nxt[key] = cand
        best = nxt
    return best[(L, COUNTS[2], COUNTS[3], COUNTS[8])]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", default="pp_k0.2")
    ap.add_argument("--model-best", default="5,4,5,4,5,5,4,5,5,4,5,4,5", help="widths of the frozen model's best so far")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    t0 = time.time()
    out = RES / a.set / "hw238"
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(RES / a.set / "oracle_train.npz")
    W = {"ov": z["W_ov"], "var": z["W_var"], "shape": z["W_shape"]}
    O60, O1 = float(z["O60"]), float(z["O1"])
    seqs = pt.multiset_width_sequences(COUNTS)
    cuts = np.concatenate([np.zeros((len(seqs), 1), np.int64), np.cumsum(seqs, 1)], 1)
    vals = {key: sum(m[cuts[:, c], cuts[:, c + 1]] for c in range(13)) for key, m in W.items()}
    eta = (vals["ov"] - O60) / (O1 - O60)
    checks = dict(n=int(len(seqs)), widths_ok=bool(np.isin(seqs, [2, 3, 8]).all()), sums_ok=bool((seqs.sum(1) == L).all()),
                  unique=bool(len(np.unique(seqs, axis=0)) == len(seqs)))
    dp = count_state_dp(W["ov"])
    checks.update(enum_min=float(vals["ov"].min()), dp_min=float(dp), dp_equal=bool(abs(dp - vals["ov"].min()) < 1e-12),
                  bounds_ok=bool(np.all((vals["ov"] >= O60 - 1e-12) & (vals["ov"] <= O1 + 1e-12))))
    print(json.dumps(checks), flush=True)
    order = np.argsort(vals["ov"])
    best = order[0]
    print(f"[{time.time() - t0:.0f} s] best {seqs[best].tolist()} eta {eta[best]:.4f}; eta quantiles 0/1/10/50 %: "
          + " ".join(f"{np.quantile(eta, q):.3f}" for q in (0, 0.01, 0.1, 0.5)), flush=True)
    # bootstrap noise of the best (per-event costs on the train pairs, top 300 orderings)
    P, cells, _, _ = ro.side_cells(a.set, ("train",))
    per, _, _ = costs(cells, len(P))
    I, J, _ = pt.intervals(L)
    col = {(int(i), int(j)): c for c, (i, j) in enumerate(zip(I, J))}
    Wm = per["ov"]
    top = order[:300]
    ev = np.stack([sum(Wm[:, col[(int(cuts[t, c]), int(cuts[t, c + 1]))]] for c in range(13)) for t in top], 1)   # (M, 300)
    rng = np.random.default_rng(0)
    M = len(ev)
    within = np.zeros(len(top), bool)
    diffs = ev - ev[:, :1]
    bs = np.empty((a.n_boot, len(top)))
    for b in range(a.n_boot):
        bs[b] = diffs[rng.integers(0, M, M)].mean(0)
    lo = np.quantile(bs, 0.025, axis=0)
    within = lo <= 0
    checks["within_bootstrap_noise_of_best"] = int(within.sum())
    print(f"[{time.time() - t0:.0f} s] orderings whose 95 % interval of the difference to the best contains 0: {within.sum()} (of the top 300)", flush=True)
    np.savez(out / "all_orderings.npz", widths=seqs, O=vals["ov"], eta=eta, W_var=vals["var"], W_shape=vals["shape"])
    # shortlist
    sel = {}
    for t in order[:10]:
        sel[int(t)] = f"hw best #{len(sel) + 1}"
    pf = pareto(np.stack([vals["ov"], vals["var"], vals["shape"]], 1)[order[:2000]])
    pf = order[:2000][pf]
    pf = pf[np.argsort(vals["ov"][pf])]
    for t in pf[np.unique(np.rint(np.linspace(0, len(pf) - 1, min(5, len(pf)))).astype(int))]:
        sel.setdefault(int(t), f"hw Pareto (W_shape {vals['shape'][t]:.5f})")
    def find(widths):
        return int(np.flatnonzero((seqs == np.asarray(widths)).all(1))[0])
    sel[find([2, 2, 2, 2, 3, 3, 3, 3, 8, 8, 8, 8, 8])] = "hw front fine (issue)"
    sel[find([8, 8, 8, 8, 8, 3, 3, 3, 3, 2, 2, 2, 2])] = "hw front coarse (issue)"
    sl = pd.read_csv(RES / a.set / "shortlist.csv")
    refs = {"oracle optimum": [int(w) for w in sl.iloc[0].widths.split()],
            "frozen-model best": [int(w) for w in a.model_best.split(",")]}
    for name, wd in refs.items():
        rc = np.concatenate([[0], np.cumsum(wd)])
        dist = np.abs(cuts - rc).sum(1)
        t = int(np.argmin(dist + 1e-9 * vals["ov"]))
        sel.setdefault(t, f"hw closest to the {name}")
    rows = [dict(name=n, widths=" ".join(map(str, seqs[t])), O=vals["ov"][t], eta=eta[t], W_var=vals["var"][t],
                 W_shape=vals["shape"][t], rank=int(np.flatnonzero(order == t)[0]) + 1) for t, n in sel.items()]
    df = pd.DataFrame(rows).sort_values("O").reset_index(drop=True)
    df.to_csv(out / "shortlist.csv", index=False, float_format="%.6g")
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    lines = ["| partition | widths | η | W_var-f | W_shape | rank of 90,090 |", "|---|---|---|---|---|---|"]
    for r in df.itertuples():
        lines.append(f"| {r.name} | {r.widths} | {r.eta:.3f} | {r.W_var:.5f} | {r.W_shape:.5f} | {r.rank} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
