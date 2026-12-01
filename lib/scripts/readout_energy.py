"""Particle issue #3, second criterion: momentum of isolated showers from the readout channels of each partition.

Data: a deterministic 5 % of the 2M-event 0-80 GeV/c single-particle sample (scripts/readout_single_cells.py), split by
a hash of the event number into 70 / 15 / 15 % (train / val_opt / test). One network (lib/readout/energy.py) per
partition, trained for 8 epochs; the partitions are those of the segmentation study (chosen on the combined dataset's
train + val_opt with the overlap oracle), plus the ePIC 7- and 8-segment readouts.

Metrics on val_opt per partition: relative error r = (p_hat - p) / p; its robust width (half the 16-84 % range) and
bias in momentum bins, and the mean of (p_hat - p)^2 / p (the training loss); paired bootstrap differences between
partitions on the same showers.

    python lib/scripts/readout_energy.py [--particle proton] [--partitions every dp B uniform epic7 epic8]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))

from lib.readout import energy as en  # noqa: E402
from lib.readout import partitions as pt  # noqa: E402
from lib.readout import showers as sh  # noqa: E402

CACHE = HERE.parents[1] / "cache"
RESULTS = HERE.parents[1] / "readout" / "results"
COMBINED = {"proton": "combined_20k_v3_coords", "pion": "combined_20k_v3_coords_pion"}
P_BINS = (0, 5, 10, 20, 40, 60, 80)
L = 60


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def partitions_from_oracle(name):
    """The segmentation study's partitions: optimum (DP) and constraints on the grouped train + val_opt."""
    z = np.load(CACHE / f"readout_{name}.npz")
    c = np.load(CACHE / f"readout_cells_{name}.npz")
    evn, sa, sb = sh.event_showers(name)
    pos = np.searchsorted(z["event_number"], evn)
    split, _ = sh.grouped_split(sa, sb, cls=np.minimum(c["overlap"], 40))
    W = z["Wm"][pos][split < 2].mean(0)
    return {
        "every layer (C = 60)": np.arange(L + 1),
        "oracle optimum (DP)": pt.optimal_partitions(W, L, 13)[13][1],
        "optimum, widths <= 10 (A)": pt.optimal_partitions(W, L, 13, allowed_widths=range(1, 11))[13][1],
        "optimum, widths 2/3/8 (B)": pt.optimal_partitions(W, L, 13, allowed_widths={2, 3, 8})[13][1],
        "near uniform": pt.near_uniform(L, 13),
        "ePIC readout, 7 segments": pt.cuts_from_widths([5, 5, 10, 10, 10, 10, 10]),
        "ePIC lfhcal.xml, 8 segments": pt.cuts_from_widths([5, 5, 5, 5, 10, 10, 10, 10]),
    }


def split_of(event_number):
    """70 / 15 / 15 % by a splitmix64 hash of the event number. It must not reuse the multiplicative hash with which
    readout_single_cells.py keeps 5 % of the events: with the same hash every kept event fell into the first part."""
    x = event_number.astype(np.uint64)
    with np.errstate(over="ignore"):
        x = x + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    u = (x >> np.uint64(11)).astype(np.float64) / 2 ** 53
    return np.where(u < 0.70, 0, np.where(u < 0.85, 1, 2))


def width_family(name, widths):
    """The oracle optimum with every channel at most W layers wide (same W as the segmentation study)."""
    z = np.load(CACHE / f"readout_{name}.npz")
    c = np.load(CACHE / f"readout_cells_{name}.npz")
    evn, sa, sb = sh.event_showers(name)
    split, _ = sh.grouped_split(sa, sb, cls=np.minimum(c["overlap"], 40))
    W = z["Wm"][np.searchsorted(z["event_number"], evn)][split < 2].mean(0)
    return {("optimum, widths <= 10 (A)" if w == 10 else f"optimum, widths <= {w}"):
            pt.optimal_partitions(W, L, 13, allowed_widths=range(1, w + 1))[13][1] for w in widths}


def width68(r):
    q16, q84 = np.quantile(r, [0.16, 0.84])
    return 0.5 * (q84 - q16)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--particle", default="proton")
    ap.add_argument("--keep", default="0.05")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--partitions", nargs="*", default=["every", "dp", "B", "uniform", "epic7"])
    ap.add_argument("--max-widths", type=int, nargs="*", default=[],
                    help="add the oracle optimum with every channel at most W layers wide, for each W")
    ap.add_argument("--tag", default="", help="suffix of the results directory")
    ap.add_argument("--seed", type=int, default=0, help="training seed (seed 0 keeps the original checkpoint names)")
    ap.add_argument("--extra", nargs="*", default=[], help="explicit partitions LABEL=w1,w2,... (widths summing to 60)")
    ap.add_argument("--eval-split", choices=("val", "test"), default="val",
                    help="test: evaluate existing checkpoints on the test showers once (never trains)")
    ap.add_argument("--pairs-optima", action="store_true",
                    help="add the oracle optima of 0-80 GeV pairs (results/oracle_pairs_<particle>/ranges.csv)")
    a = ap.parse_args()
    d = dict(np.load(CACHE / f"readout_single_{a.particle}_k{a.keep}.npz"))
    n = len(d["event_number"])
    split = split_of(d["event_number"])
    frac = np.bincount(split, minlength=3) / n
    if np.any(np.abs(frac - (0.70, 0.15, 0.15)) > 0.01):
        raise ValueError(f"split fractions {frac} differ from 70/15/15")
    kin = pd.DataFrame({"p": d["momentum"], "t": d["theta"], "f": d["phi"]})
    dup = int(kin.duplicated().sum())
    log(f"{a.particle}: {n:,} showers, {len(d['e']):,} cells, p {d['momentum'].min():.2f}-{d['momentum'].max():.2f} GeV/c; "
        f"split {np.bincount(split).tolist()}; duplicated (p, theta, phi): {dup}")
    store = en.SingleStore(d)
    ids = {s: torch.as_tensor(np.flatnonzero(split == i), device="cuda") for i, s in enumerate(("train", "val", "test"))}
    named = partitions_from_oracle(COMBINED[a.particle])
    short = dict(zip(["every", "dp", "A", "B", "uniform", "epic7", "epic8"], named))
    named = {short[k]: named[short[k]] for k in a.partitions}
    if a.max_widths:
        named.update(width_family(COMBINED[a.particle], a.max_widths))
    for spec_ in a.extra:
        lab, ws = spec_.rsplit("=", 1)
        named[lab] = pt.cuts_from_widths([int(x) for x in ws.split(",")])
    if a.pairs_optima:
        rp = pd.read_csv(RESULTS / f"oracle_pairs_{a.particle}" / "ranges.csv").set_index("range")
        for lab, col in (("optimum of 0-80 GeV pairs", "opt13_widths"), ("optimum of 0-80 GeV pairs, widths <= 15", "widths W<=15")):
            named[lab] = pt.cuts_from_widths([int(x) for x in rp.loc["0-80", col].split()])
    out = RESULTS / (f"energy_{a.particle}" + ("" if a.epochs == 8 else f"_e{a.epochs}") + a.tag + ("" if a.seed == 0 else f"_seed{a.seed}")
                     + ("" if a.eval_split == "val" else "_test"))
    ev_part = "val" if a.eval_split == "val" else "test"
    out.mkdir(parents=True, exist_ok=True)
    ckpt = CACHE / "readout_energy" / a.particle
    ckpt.mkdir(parents=True, exist_ok=True)
    p_val = d["momentum"][split == (1 if ev_part == "val" else 2)]
    rows, preds = [], {}
    for label, cuts in named.items():
        tag = ("".join(ch if ch.isalnum() else "_" for ch in label).strip("_").lower() + ("" if a.epochs == 8 else f"_e{a.epochs}")
               + ("" if a.seed == 0 else f"_seed{a.seed}"))
        path = ckpt / f"{tag}.pt"
        torch.manual_seed(2000 + a.seed)
        model = en.EnergyNet().cuda()
        if path.exists():
            model.load_state_dict(torch.load(path, map_location="cuda"))
            info = json.loads(path.with_suffix(".json").read_text())
        elif ev_part == "test":
            log(f"  {label}: no checkpoint, skipped on the test split")
            continue
        else:
            log(f"training {label} (widths {np.diff(cuts).tolist()})")
            t0 = time.time()
            hist = en.train(model, store, ids["train"], cuts, epochs=a.epochs, seed=a.seed, log=log)
            torch.save(model.state_dict(), path)
            info = {"loss_per_epoch": hist, "seconds": time.time() - t0, "max_loss_increase": float(max(np.diff(hist), default=0))}
            path.with_suffix(".json").write_text(json.dumps(info))
        model.eval()
        ph = en.predict(model, store, ids[ev_part], cuts)
        preds[label] = ph
        r = (ph - p_val) / p_val
        row = dict(partition=label, C=len(cuts) - 1, widths=" ".join(map(str, np.diff(cuts))), final_loss=info["loss_per_epoch"][-1],
                   unstable=info["max_loss_increase"] > 0.05 * info["loss_per_epoch"][0],
                   loss_val=float(np.mean((ph - p_val) ** 2 / np.maximum(p_val, 0.5))), mae_gev=float(np.mean(np.abs(ph - p_val))))
        for lo, hi in zip(P_BINS[:-1], P_BINS[1:]):
            m = (p_val >= lo) & (p_val < hi)
            row[f"w68_{lo}_{hi}"] = width68(r[m])
            row[f"bias_{lo}_{hi}"] = float(np.median(r[m]))
        rows.append(row)
        log(f"  {label:28s} val loss {row['loss_val']:.4f}, MAE {row['mae_gev']:.3f} GeV/c, width68 by p bin "
            + " ".join(f"{row[f'w68_{lo}_{hi}']:.3f}" for lo, hi in zip(P_BINS[:-1], P_BINS[1:])))
        del model
        torch.cuda.empty_cache()
    t = pd.DataFrame(rows)
    t.to_csv(out / "partitions_val.csv", index=False, float_format="%.6g")
    # paired differences of the per-shower loss against every layer
    ref = "every layer (C = 60)"
    pair = []
    if ref in preds:
        rng = np.random.default_rng(0)
        l_ref = (preds[ref] - p_val) ** 2 / np.maximum(p_val, 0.5)
        for label, ph in preds.items():
            if label == ref:
                continue
            dd = (ph - p_val) ** 2 / np.maximum(p_val, 0.5) - l_ref
            bs = np.array([dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(2000)])
            pair.append(dict(partition=label, minus=ref, mean_diff=dd.mean(), ci_lo=np.quantile(bs, 0.025), ci_hi=np.quantile(bs, 0.975)))
            log(f"  {label} - {ref}: loss difference {dd.mean():+.4f} [{np.quantile(bs, 0.025):+.4f}, {np.quantile(bs, 0.975):+.4f}]")
        pd.DataFrame(pair).to_csv(out / "paired_val.csv", index=False, float_format="%.6g")
    figure(out, a.particle, t)
    (out / "summary.json").write_text(json.dumps(dict(particle=a.particle, showers=n, split=np.bincount(split).tolist(),
                                                      duplicated_kinematics=dup, epochs=a.epochs), indent=1))
    log(f"written to {out}")


def figure(out, particle, t):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6.5, 4))
    centres = [(lo + hi) / 2 for lo, hi in zip(P_BINS[:-1], P_BINS[1:])]
    for _, r in t.iterrows():
        ax.plot(centres, [r[f"w68_{lo}_{hi}"] for lo, hi in zip(P_BINS[:-1], P_BINS[1:])], marker="o", lw=1.6, ms=4,
                label=f"{r.partition} (C = {r.C})")
    ax.set(xlabel="incident momentum p (GeV/c)", ylabel="width of (p_hat - p) / p (half 16-84 % range)",
           title=f"{particle}: momentum from the readout channels (val_opt)")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "resolution_vs_p.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
