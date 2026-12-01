"""Particle issue #3, phase I: local refinement of the best shortlisted partitions with the frozen model (section 3.5).

Around the current partition every internal cut is moved by +-1 layer (at most 24 valid neighbours). All neighbours
are evaluated with the frozen segmentation models on val_opt, all seeds (scripts/readout13_frozen.py, in parallel
processes, each partition once). A neighbour is accepted only if its MAE_w is lower than the current one's and the
paired bootstrap 95 % interval of the difference excludes zero. The MAE_w is taken per event as the mean over the
seeds, and the bootstrap resamples the events. The best such neighbour is taken, and the next round starts from it;
the search stops when no neighbour is accepted.

    python lib/scripts/readout13_search.py --start "best=3,2,2,..." [--start ...] [--parallel 6]
Output: lib/readout/results/readout13/<set>/search/ (cache of per-event metrics, path.csv)
"""

import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import argparse  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve()
LIB = HERE.parents[1]
RES = LIB / "readout" / "results" / "readout13"
PY = "/home/user/.venv/bin/python"


def log(t0, msg):
    print(f"[{time.time() - t0:7.1f} s] {msg}", flush=True)


def wkey(widths):
    return "-".join(map(str, widths))


def neighbours(widths):
    """Partitions with one internal cut moved by +-1 layer (all widths stay >= 1)."""
    cuts = np.concatenate([[0], np.cumsum(widths)])
    out = []
    for c in range(1, len(cuts) - 1):
        for d in (-1, 1):
            n = cuts.copy()
            n[c] += d
            if n[c] > n[c - 1] and n[c] < n[c + 1]:
                out.append(tuple(int(x) for x in np.diff(n)))
    return out


def evaluate(set_name, todo, cache, seeds, parallel, t0):
    """Per-event MAE_w (mean over seeds) for every widths tuple in todo that is not cached yet."""
    todo = [w for w in dict.fromkeys(todo) if not (cache / f"{wkey(w)}.npz").exists()]
    groups = [todo[i::parallel] for i in range(parallel) if todo[i::parallel]]
    procs = []
    for gi, g in enumerate(groups):
        spec = ";".join(f"{wkey(w)}=" + ",".join(map(str, w)) for w in g)
        tag = f"_search_{os.getpid()}_{gi}"
        cmd = [PY, str(HERE.parent / "readout13_frozen.py"), "--set", set_name, "--split", "val", "--partitions", spec,
               "--no-reference", "--tag", tag, "--seeds", *map(str, seeds)]
        logf = open(cache / f"eval{tag}.log", "w")
        procs.append((subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUNBUFFERED": "1"}), tag, g))
    for p, tag, g in procs:
        if p.wait() != 0:
            raise RuntimeError(f"evaluation {tag} failed, see {cache / f'eval{tag}.log'}")
        z = np.load(RES / set_name / f"frozen_val{tag}" / "per_event.npz")
        for w in g:
            lab = wkey(w)
            mae = np.mean([z[f"{lab}|seed{s}|mae_w"] for s in seeds], 0)
            rel = np.mean([np.abs(z[f"{lab}|seed{s}|rel_A"]) for s in seeds], 0)
            np.savez(cache / f"{lab}.npz", pair=z["pair"], mae_w=mae, abs_rel_A=rel, control=z["control"])
    if todo:
        log(t0, f"evaluated {len(todo)} partitions")


def load(cache, w):
    return np.load(cache / f"{wkey(w)}.npz")


def boot(d, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    m = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    return float(d.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", default="pp_k0.2")
    ap.add_argument("--start", action="append", required=True, help="LABEL=w1,w2,...")
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--max-rounds", type=int, default=6)
    a = ap.parse_args()
    t0 = time.time()
    cache = RES / a.set / "search"
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec_ in a.start:
        label, ws = spec_.rsplit("=", 1)
        cur = tuple(int(x) for x in ws.split(","))
        evaluate(a.set, [cur], cache, a.seeds, a.parallel, t0)
        for rnd in range(a.max_rounds):
            nb = neighbours(cur)
            evaluate(a.set, nb, cache, a.seeds, a.parallel, t0)
            base = load(cache, cur)
            best = None
            for w in nb:
                z = load(cache, w)
                assert np.array_equal(z["pair"], base["pair"]), "events differ between evaluations"
                d, lo, hi = boot(z["mae_w"] - base["mae_w"])
                rows.append(dict(start=label, round=rnd, current=wkey(cur), candidate=wkey(w), mae_w=float(z["mae_w"].mean()),
                                 current_mae_w=float(base["mae_w"].mean()), diff=d, ci_lo=lo, ci_hi=hi, accepted=False))
                if hi < 0 and (best is None or d < best[1]):
                    best = (w, d, len(rows) - 1)
            pd.DataFrame(rows).to_csv(cache / "path.csv", index=False, float_format="%.6g")
            if best is None:
                log(t0, f"{label}: round {rnd}, no significant improvement around {wkey(cur)} (MAE_w {base['mae_w'].mean():.5f})")
                break
            rows[best[2]]["accepted"] = True
            log(t0, f"{label}: round {rnd}, {wkey(cur)} -> {wkey(best[0])} (MAE_w {best[1]:+.5f})")
            cur = best[0]
        pd.DataFrame(rows).to_csv(cache / "path.csv", index=False, float_format="%.6g")
        log(t0, f"{label}: final {wkey(cur)}, MAE_w {load(cache, cur)['mae_w'].mean():.5f}")


if __name__ == "__main__":
    main()
