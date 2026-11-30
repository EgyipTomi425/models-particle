"""Particle issue #3: network-in-the-loop search for the 13-channel partition (proton pairs, grouped split).

1. One partition-conditioned network (net3, new A+B pairs of training showers every epoch) is trained on random
   13-channel partitions: Dirichlet widths in random order, the same sorted from fine to coarse, and perturbed oracle
   candidates.
2. Candidates: the oracle optimum under every maximum width W = 5 ... 60, the 200 best partitions of the oracle (k-best
   dynamic programme), the constraint-B optimum, equal quantiles, near uniform, geometric widths and 200 random ones.
3. val_opt is split in two halves by a hash of the event number. All candidates are evaluated on both halves; a
   steepest-descent search over +-1 moves of single cuts starts from the three best candidates on half A.
   Selection uses half A only; half B gives the unbiased value of the selected partitions.
The per-layer MAE of lib/readout/train.py is the objective; the oracle eta of each candidate is reported with it.

    python lib/scripts/readout_search.py [--synth 15000] [--epochs 8]
"""

import argparse
import heapq
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))

from lib.readout import partitions as pt  # noqa: E402
from lib.readout import showers as sh  # noqa: E402
from lib.readout import train as tr  # noqa: E402
from lib.readout.net3 import SparseFactorisedSegNet  # noqa: E402

spec = importlib.util.spec_from_file_location("rm", HERE.parent / "readout_models.py")
rm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rm)

L, C = 60, 13
CLASSES = (0, 10, 20, 30, 40)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def k_best(W, k):
    """The k partitions of [0, L) into C intervals with the lowest additive cost (k-best dynamic programme)."""
    _, _, flat = pt.intervals(L)
    cost = lambda i, j: W[flat[i, j]]  # noqa: E731
    best = {(0, 0): [(0.0, ())]}
    for c in range(1, C + 1):
        for j in range(c, L - (C - c) + 1):
            cand = []
            for i in range(c - 1, j):
                for v, path in best.get((c - 1, i), []):
                    cand.append((v + cost(i, j), path + (j,)))
            best[(c, j)] = heapq.nsmallest(k, cand)
    return [(v, np.array((0,) + p)) for v, p in best[(C, L)]]


def widths_key(cuts):
    return " ".join(map(str, np.diff(cuts)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", default="combined_20k_v3_coords")
    ap.add_argument("--synth", type=int, default=15000)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--random", type=int, default=200)
    ap.add_argument("--kbest", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0, help="seed of the conditioned network (a second seed checks the ranking)")
    a = ap.parse_args()
    name = a.dataset
    out = rm.RESULTS / (f"search_{name}_net3_synth{a.synth}" + ("" if a.seed == 0 else f"_seed{a.seed}"))
    out.mkdir(parents=True, exist_ok=True)
    c = rm.load_cells(name)
    store = tr.CellStore(c)
    evn, sa, sb = sh.event_showers(name)
    ov = np.minimum(c["overlap"], 40)
    split, _ = sh.grouped_split(sa, sb, cls=ov)
    val = np.flatnonzero(split == 1)
    u = ((c["event_number"][val].astype(np.uint64) * np.uint64(0x9E3779B1)) % np.uint64(2 ** 32)) / 2 ** 32
    half = {"A": val[u < 0.5], "B": val[u >= 0.5]}
    log(f"{name}: val_opt {len(val)} events -> half A {len(half['A'])}, half B {len(half['B'])}")
    Wm, o60, o1 = rm.oracle_events(name, c["event_number"])
    W_tv = Wm[split < 2].mean(0)

    # candidates
    cands = {}
    def add(label, cuts):
        cuts = np.asarray(cuts)
        key = widths_key(cuts)
        if key not in cands:
            cands[key] = dict(label=label, cuts=cuts)
    for Wmax in range(5, L + 1):
        add(f"oracle optimum, widths <= {Wmax}", pt.optimal_partitions(W_tv, L, C, allowed_widths=range(1, Wmax + 1))[C][1])
    add("optimum, widths 2/3/8 (B)", pt.optimal_partitions(W_tv, L, C, allowed_widths={2, 3, 8})[C][1])
    cell_tv = (split < 2)[c["ev"]]
    profile = np.bincount(c["k"][cell_tv].astype(np.int64), weights=(c["ea"] + c["eb"])[cell_tv], minlength=L)
    add("equal energy quantiles", pt.equal_quantiles(profile / profile.sum(), C))
    add("near uniform", pt.near_uniform(L, C))
    for r in (1.1, 1.2, 1.3, 1.4):
        add(f"geometric {r}", pt.geometric(L, C, r))
    t0 = time.time()
    kb = k_best(W_tv, a.kbest)
    log(f"k-best: {len(kb)} partitions in {time.time() - t0:.0f} s, cost {kb[0][0]:.6f} ... {kb[-1][0]:.6f}")
    if abs(kb[0][0] - pt.optimal_partitions(W_tv, L, C)[C][0]) > 1e-12:
        raise ValueError("k-best and the dynamic programme disagree on the optimum")
    for i, (_, cuts) in enumerate(kb):
        add(f"oracle rank {i + 1}", cuts)
    rng = np.random.default_rng(1)
    for i in range(a.random):
        w = tr.random_widths(rng, C)
        if i % 2:
            w = np.sort(w)
        add(f"random {i}", pt.cuts_from_widths(w))
    log(f"{len(cands)} distinct candidates")
    pool = [v["cuts"] for v in cands.values() if not v["label"].startswith("random")]

    # conditioned model
    def sampler(rng_):
        r = rng_.random()
        if r < 0.35:
            return pt.cuts_from_widths(tr.random_widths(rng_, C))
        if r < 0.70:
            return pt.cuts_from_widths(np.sort(tr.random_widths(rng_, C)))
        cuts = pool[rng_.integers(len(pool))].copy()
        for _ in range(rng_.integers(0, 4)):
            i = rng_.integers(1, C)
            step = rng_.choice((-1, 1))
            if cuts[i - 1] < cuts[i] + step < cuts[i + 1]:
                cuts[i] += step
        return cuts
    ckpt = rm.CACHE / "readout_models" / name / (f"cond13_net3_gs_synth{a.synth}{'' if a.epochs == 8 else f'_e{a.epochs}'}"
                                                   + ("" if a.seed == 0 else f"_seed{a.seed}") + ".pt")
    model = SparseFactorisedSegNet().cuda()
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location="cuda"))
        info = json.loads(ckpt.with_suffix(".json").read_text())
    else:
        train_store = sh.ShowerStore(c, sa, sb, split, n_synth=a.synth)
        torch.manual_seed(1000 + a.seed)
        model = SparseFactorisedSegNet().cuda()
        t0 = time.time()
        log("training the conditioned network")
        hist = tr.train(model, train_store, torch.arange(len(train_store.base) + a.synth, device="cuda"), sampler,
                        epochs=a.epochs, seed=a.seed, log=log)
        info = {"loss_per_epoch": hist, "seconds": time.time() - t0, "max_loss_increase": float(max(np.diff(hist), default=0))}
        torch.save(model.state_dict(), ckpt)
        ckpt.with_suffix(".json").write_text(json.dumps(info))
        del train_store
        torch.cuda.empty_cache()
    model.eval()
    ids = {h: torch.as_tensor(v, device="cuda") for h, v in half.items()}

    def evaluate(cuts):
        res = {}
        for h in ("A", "B"):
            m = tr.evaluate(model, store, ids[h], cuts)
            res[h] = m["mae_layer"]
        return res

    rows, per_event = [], {}
    t0 = time.time()
    for key, v in cands.items():
        res = evaluate(v["cuts"])
        per_event[key] = res
        rows.append(dict(label=v["label"], widths=key, max_width=int(np.diff(v["cuts"]).max()),
                         oracle_eta_A=rm.eta_of(Wm[half["A"]], o60[half["A"]], o1[half["A"]], v["cuts"]),
                         oracle_eta_val=rm.eta_of(Wm[val], o60[val], o1[val], v["cuts"]),
                         mae_A=res["A"].mean(), mae_B=res["B"].mean(),
                         **{f"mae_B_ov{cl}": res["B"][ov[half["B"]] == cl].mean() for cl in CLASSES}))
    log(f"evaluated {len(rows)} candidates in {time.time() - t0:.0f} s")
    t = pd.DataFrame(rows).sort_values("mae_A")
    from scipy.stats import spearmanr
    rho_A = spearmanr(t.oracle_eta_A, t.mae_A).statistic
    rho_AB = spearmanr(t.mae_A, t.mae_B).statistic
    log(f"Spearman: oracle eta vs network (half A) {rho_A:.3f}; network half A vs half B {rho_AB:.3f}")

    # steepest descent over +-1 cut moves, on half A
    def neighbours(cuts):
        for i in range(1, C):
            for step in (-1, 1):
                if cuts[i - 1] < cuts[i] + step < cuts[i + 1]:
                    nb = cuts.copy()
                    nb[i] += step
                    yield nb
    cache = {k: v["A"].mean() for k, v in per_event.items()}

    def score(cuts):
        key = widths_key(cuts)
        if key not in cache:
            res = evaluate(cuts)
            per_event[key] = res
            cache[key] = res["A"].mean()
            rows.append(dict(label="local search", widths=key, max_width=int(np.diff(cuts).max()),
                             oracle_eta_A=rm.eta_of(Wm[half["A"]], o60[half["A"]], o1[half["A"]], cuts),
                             oracle_eta_val=rm.eta_of(Wm[val], o60[val], o1[val], cuts),
                             mae_A=res["A"].mean(), mae_B=res["B"].mean(),
                             **{f"mae_B_ov{cl}": res["B"][ov[half["B"]] == cl].mean() for cl in CLASSES}))
        return cache[key]
    paths = []
    for start in t.widths.head(3):
        cuts = pt.cuts_from_widths([int(x) for x in start.split()])
        cur = score(cuts)
        path = [(widths_key(cuts), cur)]
        for _ in range(20):
            best = min(((score(nb), widths_key(nb), nb) for nb in neighbours(cuts)), key=lambda x: x[0])
            if best[0] >= cur:
                break
            cur, cuts = best[0], best[2]
            path.append((best[1], cur))
        paths.append(dict(start=start, end=path[-1][0], steps=len(path) - 1, mae_A_start=path[0][1], mae_A_end=path[-1][1],
                          mae_B_start=per_event[start]["B"].mean(), mae_B_end=per_event[path[-1][0]]["B"].mean(),
                          path=" | ".join(p for p, _ in path)))
        log(f"local search from {start}: {len(path) - 1} steps -> {path[-1][0]}, half A {path[0][1]:.4f} -> {path[-1][1]:.4f}, "
            f"half B {paths[-1]['mae_B_start']:.4f} -> {paths[-1]['mae_B_end']:.4f}")
    t = pd.DataFrame(rows).sort_values("mae_A")
    t.to_csv(out / "candidates.csv", index=False, float_format="%.6g")
    pd.DataFrame(paths).to_csv(out / "local_search.csv", index=False, float_format="%.6g")

    # paired differences on half B against the oracle optimum, for the best 15 on half A and the width family
    dp_key = widths_key(pt.optimal_partitions(W_tv, L, C)[C][1])
    ref = per_event[dp_key]["B"]
    show = list(dict.fromkeys(list(t.widths.head(15)) + [widths_key(v["cuts"]) for v in cands.values()
                                                         if v["label"].startswith("oracle optimum, widths <=")]))
    pair = []
    for key in show:
        d, lo, hi = rm.paired(per_event[key]["B"], ref)
        row = t[t.widths == key].iloc[0]
        pair.append(dict(widths=key, label=row.label, max_width=row.max_width, oracle_eta_val=row.oracle_eta_val,
                         mae_A=row.mae_A, mae_B=row.mae_B, diff_B_vs_oracle_optimum=d, ci_lo=lo, ci_hi=hi))
    pd.DataFrame(pair).to_csv(out / "half_B_vs_oracle_optimum.csv", index=False, float_format="%.6g")
    (out / "summary.json").write_text(json.dumps(dict(
        candidates=len(t), spearman_oracle_vs_network_A=rho_A, spearman_halfA_vs_halfB=rho_AB, conditioned=info,
        best_on_A=t.iloc[0][["label", "widths", "mae_A", "mae_B", "oracle_eta_val"]].to_dict()), indent=1, default=str))
    figure(out, t)
    log(f"written to {out}")


def figure(out, t):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    kinds = {"random": "#999999", "oracle rank": "#56B4E9", "oracle optimum, widths": "#0072B2", "local search": "#D55E00"}
    for kind, col in kinds.items():
        s = t[t.label.str.startswith(kind)]
        axs[0].scatter(s.oracle_eta_val, s.mae_B, s=10, color=col, label=kind, alpha=0.8)
    other = t[~t.label.str.startswith(tuple(kinds))]
    axs[0].scatter(other.oracle_eta_val, other.mae_B, s=18, color="#E69F00", marker="D", label="named")
    axs[0].set(xlabel="oracle eta (val_opt)", ylabel="per-layer MAE, conditioned network (val_opt half B)",
               title="all candidates")
    axs[0].legend(frameon=False, fontsize=7)
    fam = t[t.label.str.startswith("oracle optimum, widths <=")].sort_values("max_width")
    axs[1].plot(fam.max_width, fam.mae_B, marker="o", ms=3, color="#0072B2")
    axs[1].set(xlabel="maximum channel width W (layers)", ylabel="per-layer MAE (val_opt half B)",
               title="oracle optimum with widths <= W: network")
    axs[2].plot(fam.max_width, fam.oracle_eta_val, marker="o", ms=3, color="#999999")
    axs[2].set(xlabel="maximum channel width W (layers)", ylabel="oracle eta (val_opt)",
               title="oracle optimum with widths <= W: oracle")
    fig.tight_layout()
    fig.savefig(out / "search.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
