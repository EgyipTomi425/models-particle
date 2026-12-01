"""Particle issue #3: evolutionary search of the 13-channel partition (mu + lambda), fitness from a segmentation model.

- Population: the mu best of the partitions already evaluated with the chosen checkpoints (--ckpt-set; default the
  readout-aware baseline variant, which has seen channel readouts in training, so the fitness is not dominated by the
  out-of-distribution effect of the frozen 60-layer model).
- Offspring (lambda per generation):
  - a parent is drawn by a tournament of two;
  - then one or two mutations: a random internal cut moved by +-1 or +-2 layers (where valid), or two adjacent
    channels of different widths swapped.
  - Inside the 2/3/8-layer hardware family (all widths in {2, 3, 8}) only swaps are used, so the children stay
    feasible.
- Fitness: MAE_w60 on val_opt, the per-cell truth and partition-invariant; lower is better. It is the mean over the
  events of the per-event value, averaged over the seeds given. Every partition is evaluated once (cache per widths):
  - --fitness frozen (default): an old-architecture checkpoint set (--ckpt-set) through scripts/readout13_frozen.py, in
    parallel processes;
  - --fitness arch:<name>: a new-architecture checkpoint of scripts/arch_pairs.py (lib/cache/arch/<set>/<name>.pt),
    evaluated in this process (about 40 s per partition).
- Selection: the mu best of parents and children. Every candidate's parent, mutation and fitness are logged. At the
  end, the final population is compared with its best by a paired bootstrap over the events.

    python lib/scripts/readout13_evolve.py --ckpt-set pp_k0.2_aware [--generations 6] [--mu 8] [--lam 16] [--family free|hw]
    python lib/scripts/readout13_evolve.py --fitness arch:xyclsz_seed0 --generations 10 --lam 24
Output: lib/readout/results/readout13/<set>/evolve_<ckpt-set or arch name>_<family>/ (cache, lineage.csv, final.csv)
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
LIB = HERE.parents[1]
RES = LIB / "readout" / "results" / "readout13"
PY = "/home/user/.venv/bin/python"
L = 60


def wkey(w):
    return "-".join(map(str, w))


def is_hw(w):
    return set(w) <= {2, 3, 8}


def mutate(w, rng, hw_only):
    w = list(w)
    for _ in range(int(rng.integers(1, 3))):
        if hw_only or rng.random() < 0.35:
            pairs = [c for c in range(len(w) - 1) if w[c] != w[c + 1]]
            if pairs:
                c = pairs[rng.integers(len(pairs))]
                w[c], w[c + 1] = w[c + 1], w[c]
        else:
            cuts = np.concatenate([[0], np.cumsum(w)])
            for _ in range(20):
                c = int(rng.integers(1, len(cuts) - 1))
                d = int(rng.choice([-2, -1, 1, 2]))
                if cuts[c - 1] < cuts[c] + d < cuts[c + 1]:
                    cuts[c] += d
                    break
            w = list(np.diff(cuts).astype(int))
    return tuple(int(x) for x in w)


def evaluate(set_name, ckpt_set, todo, cache, seeds, parallel, t0):
    todo = [w for w in dict.fromkeys(todo) if not (cache / f"{wkey(w)}.npz").exists()]
    groups = [todo[i::parallel] for i in range(parallel) if todo[i::parallel]]
    procs = []
    for gi, g in enumerate(groups):
        spec = ";".join(f"{wkey(w)}=" + ",".join(map(str, w)) for w in g)
        tag = f"_evolve_{os.getpid()}_{gi}"
        cmd = [PY, str(HERE.parent / "readout13_frozen.py"), "--set", set_name, "--split", "val", "--partitions", spec,
               "--no-reference", "--tag", tag, "--ckpt-set", ckpt_set, "--seeds", *map(str, seeds)]
        lf = open(cache / f"eval{tag}.log", "w")
        procs.append((subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUNBUFFERED": "1"}), tag, g))
    for p, tag, g in procs:
        if p.wait() != 0:
            raise RuntimeError(f"evaluation {tag} failed, see {cache / f'eval{tag}.log'}")
        z = np.load(RES / set_name / f"frozen_val{tag}" / "per_event.npz")
        for w in g:
            lab = wkey(w)
            out = {k: np.mean([z[f"{lab}|seed{s}|{k}"] for s in seeds], 0) for k in ("mae_w", "mae_w60")}
            out["abs_rel_A"] = np.mean([np.abs(z[f"{lab}|seed{s}|rel_A"]) for s in seeds], 0)
            np.savez(cache / f"{lab}.npz", pair=z["pair"], control=z["control"], **out)
    if todo:
        print(f"[{time.time() - t0:7.1f} s] evaluated {len(todo)} partitions", flush=True)


class ArchFitness:
    """In-process evaluation of a new-architecture checkpoint (scripts/arch_pairs.py) on the val_opt pairs."""

    def __init__(self, set_name, name, d, z_layers, amp=True):
        import torch
        sys.path.insert(0, str(HERE.parent))
        import arch_pairs as A
        _, store_va, va_p, _ = A.build_stores(set_name, train=False)
        self.torch, self.A = torch, A
        self.view = A.Merged(store_va)
        self.ids = torch.arange(len(va_p), device="cuda")
        self.info = A.val_info(set_name, va_p)
        self.model = A.make_model(name.split("_")[0], d, z_layers)
        self.model.load_state_dict(torch.load(A.LIB / "cache" / "arch" / set_name / f"{name}.pt", map_location="cuda"))
        self.model.eval()
        self.set_name, self.name, self.amp = set_name, name, amp

    def prefill(self, cache):
        """Partitions already evaluated with this very checkpoint by arch_pairs.py (its folders arch_<name>_val and
        arch_<name>_extra_val, not the fine-tuned ones) go into the cache without a new evaluation."""
        n = 0
        for folder in (RES / self.set_name / f"arch_{self.name}_val", RES / self.set_name / f"arch_{self.name}_extra_val"):
            if not (folder / "summary.csv").exists():
                continue
            z = np.load(folder / "per_event.npz")
            if not np.array_equal(z["pair"], self.info["pair"]):
                raise RuntimeError(f"{folder}: other events")
            for r in pd.read_csv(folder / "summary.csv").itertuples():
                w = tuple(int(x) for x in str(r.widths).split())
                f = cache / f"{wkey(w)}.npz"
                if len(w) == 13 and not f.exists():
                    (seed,) = {k.split("|")[1] for k in z.files if k.startswith(r.partition + "|seed")}
                    g = lambda m: z[f"{r.partition}|{seed}|{m}"]  # noqa: E731
                    np.savez(f, pair=self.info["pair"], control=self.info["control"], mae_w=g("mae_w"), mae_w60=g("mae_w60"),
                             abs_rel_A=np.abs(g("rel_A")))
                    n += 1
        return n

    def __call__(self, todo, cache, t0):
        todo = [w for w in dict.fromkeys(todo) if not (cache / f"{wkey(w)}.npz").exists()]
        for w in todo:
            m = self.A.tr.evaluate(self.model, self.view, self.ids, np.concatenate([[0], np.cumsum(w)]), amp=self.amp)
            np.savez(cache / f"{wkey(w)}.npz", pair=self.info["pair"], control=self.info["control"], mae_w=m["mae_channel"],
                     mae_w60=m["mae_layer"], abs_rel_A=np.abs(m["ea_rel"]))
        if todo:
            print(f"[{time.time() - t0:7.1f} s] evaluated {len(todo)} partitions", flush=True)


def fitness(cache, w):
    return float(np.load(cache / f"{wkey(w)}.npz")["mae_w60"].mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", default="pp_k0.2")
    ap.add_argument("--ckpt-set", default="pp_k0.2_aware")
    ap.add_argument("--seeds", nargs="*", type=int, default=[0])
    ap.add_argument("--family", choices=("free", "hw"), default="free")
    ap.add_argument("--generations", type=int, default=6)
    ap.add_argument("--mu", type=int, default=8)
    ap.add_argument("--lam", type=int, default=16)
    ap.add_argument("--parallel", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fitness", default="frozen", help="'frozen' (old architecture, --ckpt-set) or 'arch:<name>'")
    ap.add_argument("--arch-d", type=int, default=96)
    ap.add_argument("--arch-z-layers", type=int, default=4)
    ap.add_argument("--arch-fp32", action="store_true", help="evaluate the new architecture in fp32 (no prefill: those were bf16)")
    ap.add_argument("--min-gain", type=float, default=1e-4, help="an improvement of the best smaller than this counts as none")
    ap.add_argument("--patience", type=int, default=3, help="stop after this many generations without improvement")
    a = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(a.seed)
    tag = a.ckpt_set if a.fitness == "frozen" else a.fitness.split(":", 1)[1]
    cache = RES / a.set / f"evolve_{tag}_{a.family}"
    cache.mkdir(parents=True, exist_ok=True)
    if a.fitness == "frozen":
        def evaluate_(todo):
            evaluate(a.set, a.ckpt_set, todo, cache, a.seeds, a.parallel, t0)
    else:
        arch_fit = ArchFitness(a.set, tag, a.arch_d, a.arch_z_layers, amp=not a.arch_fp32)
        if a.arch_fp32:
            cache = RES / a.set / f"evolve_{tag}_fp32_{a.family}"
            cache.mkdir(parents=True, exist_ok=True)
        else:
            print(f"[{time.time() - t0:7.1f} s] {arch_fit.prefill(cache)} partitions taken from the evaluations of {tag}", flush=True)

        def evaluate_(todo):
            arch_fit(todo, cache, t0)
    start = []
    for f in (RES / a.set / "shortlist.csv", RES / a.set / "hw238" / "shortlist.csv"):
        start += [tuple(int(x) for x in r.widths.split()) for r in pd.read_csv(f).itertuples()]
    # the oracle optima with the widest channel <= W (W = 5, 6, 7, 8, 9, 10, 12, 15, 20; always 13 channels)
    start += [(5, 3, 3, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5), (3, 3, 3, 3, 3, 4, 5, 6, 6, 6, 6, 6, 6), (3, 3, 2, 2, 3, 3, 4, 5, 7, 7, 7, 7, 7),
              (3, 3, 2, 2, 2, 3, 3, 4, 6, 8, 8, 8, 8), (3, 2, 2, 2, 2, 3, 3, 4, 5, 7, 9, 9, 9), (3, 2, 2, 2, 2, 2, 3, 3, 4, 7, 10, 10, 10),
              (3, 2, 2, 2, 2, 2, 3, 3, 4, 5, 8, 12, 12), (3, 2, 2, 2, 2, 2, 2, 3, 3, 4, 7, 13, 15), (3, 2, 2, 2, 2, 2, 2, 3, 3, 4, 6, 9, 20)]
    if any(len(w) != 13 or sum(w) != 60 for w in start):
        raise ValueError("every start partition must have 13 channels summing to 60 layers")
    start = list(dict.fromkeys(w for w in start if (is_hw(w) if a.family == "hw" else True)))
    evaluate_(start)
    pop = sorted(start, key=lambda w: fitness(cache, w))[:a.mu]
    lineage = [dict(generation=0, widths=wkey(w), parent="", fitness=fitness(cache, w)) for w in start]
    print(f"[{time.time() - t0:7.1f} s] generation 0: best {wkey(pop[0])} {fitness(cache, pop[0]):.5f}", flush=True)
    stale = 0
    for g in range(1, a.generations + 1):
        kids, parents = [], []
        while len(kids) < a.lam:
            i, j = rng.integers(len(pop), size=2)
            par = pop[i] if fitness(cache, pop[i]) <= fitness(cache, pop[j]) else pop[j]
            child = mutate(par, rng, a.family == "hw" or is_hw(par) and rng.random() < 0.5)
            if a.family == "hw" and not is_hw(child):
                continue
            if child not in pop and child not in kids:
                kids.append(child)
                parents.append(par)
        evaluate_(kids)
        for c, par in zip(kids, parents):
            lineage.append(dict(generation=g, widths=wkey(c), parent=wkey(par), fitness=fitness(cache, c)))
        best_before = fitness(cache, pop[0])
        pop = sorted(set(pop) | set(kids), key=lambda w: fitness(cache, w))[:a.mu]
        pd.DataFrame(lineage).to_csv(cache / "lineage.csv", index=False, float_format="%.6g")
        improved = fitness(cache, pop[0]) < best_before - a.min_gain
        stale = 0 if improved else stale + 1
        print(f"[{time.time() - t0:7.1f} s] generation {g}: best {wkey(pop[0])} {fitness(cache, pop[0]):.5f} "
              f"({'improved' if improved else 'no improvement'}); population " + " ".join(f"{fitness(cache, w):.4f}" for w in pop), flush=True)
        if stale >= a.patience:
            break
    best = np.load(cache / f"{wkey(pop[0])}.npz")["mae_w60"]
    rows = []
    for w in pop:
        z = np.load(cache / f"{wkey(w)}.npz")
        d = z["mae_w60"] - best
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(1000)])
        rows.append(dict(widths=wkey(w), mae_w60=float(z["mae_w60"].mean()), mae_w=float(z["mae_w"].mean()),
                         median_abs_rel_A=float(np.median(z["abs_rel_A"])), d_to_best=float(d.mean()),
                         ci_lo=float(np.quantile(bs, 0.025)), ci_hi=float(np.quantile(bs, 0.975)), hw=is_hw(w)))
    pd.DataFrame(rows).to_csv(cache / "final.csv", index=False, float_format="%.6g")
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
