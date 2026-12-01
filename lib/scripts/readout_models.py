"""Particle issue #3, step 2: the segmentation network on the readout channels of a combined A+B dataset.

- Partitions are chosen on train + val_opt only: the dynamic-programme optimum of the overlap oracle and the optima under
  the hardware constraints A (widths <= 10) and B (widths 2, 3, 8); plus the near-uniform partition and the current ePIC
  readout (7 segments) and every layer (C = 60) as references.
- Specialists: one network per partition, two seeds each, 8 epochs (the library's convention).
- One network conditioned on the partition, trained on random 13-channel partitions (Dirichlet widths, from very uneven
  to even); it scores 300 random partitions with the same weights, compared with the oracle's ranking.
- Everything is scored on val_opt with per-event paired differences; the locked test split is used once, at the end,
  for the reference, the best 13-channel specialist on val_opt and the near-uniform partition.

Checkpoints go to lib/cache/readout_models/<dataset>/ (a rerun skips trained models); small results to
lib/readout/results/models_<dataset>/.

    python lib/scripts/readout_models.py [--dataset combined_20k_v3_coords] [--seeds 2] [--random 300]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))

import torch  # noqa: E402

from lib.readout import partitions as pt  # noqa: E402
from lib.readout import towers  # noqa: E402
from lib.readout import train as tr  # noqa: E402
from lib.readout.net import ReadoutSegNet  # noqa: E402
from lib.readout.net2 import FactorisedSegNet  # noqa: E402
from lib.readout.net3 import SparseFactorisedSegNet  # noqa: E402
from lib.readout import showers as sh  # noqa: E402

L = 60
CACHE = HERE.parents[1] / "cache"
RESULTS = HERE.parents[1] / "readout" / "results"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_cells(name):
    path = CACHE / f"readout_cells_{name}.npz"
    if path.exists():
        return dict(np.load(path))
    c = towers.build_cells(name)
    np.savez_compressed(path, **c)
    return c


def oracle_events(name, event_number):
    """Per-event interval costs W_m (numpy, float64) aligned with `event_number`, from the oracle's cache."""
    z = np.load(CACHE / f"readout_{name}.npz")
    pos = np.searchsorted(z["event_number"], event_number)
    assert np.all(z["event_number"][pos] == event_number)
    return z["Wm"][pos], z["O60_direct"][pos], z["O1_direct"][pos]


def eta_of(Wm, o60, o1, cuts):
    _, _, flat = pt.intervals(L)
    o = Wm[:, flat[cuts[:-1], cuts[1:]]].sum(1)
    return (o.mean() - o60.mean()) / (o1.mean() - o60.mean())


def summarise(m):
    a = np.abs(m["ea_rel"])
    return dict(mae_layer=m["mae_layer"].mean(), mae_layer_se=m["mae_layer"].std() / np.sqrt(len(a)),
                mae_channel=m["mae_channel"].mean(), floor_layer=m["floor_layer"].mean(),
                ea_abs_median=np.median(a), ea_bias=m["ea_rel"].mean(), swapped=m["swapped"].mean(),
                lost=float(np.mean(m["lost"])) if "lost" in m else 0.0)


def paired(a, b, n_boot=2000, seed=0):
    """Mean of a - b over the same events, with a percentile bootstrap 95 % interval."""
    d = a - b
    rng = np.random.default_rng(seed)
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    return d.mean(), np.quantile(bs, 0.025), np.quantile(bs, 0.975)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", default="combined_20k_v3_coords")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--random", type=int, default=300)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--partitions", nargs="*", default=None, help="subset of: every dp A B quantile uniform epic7")
    ap.add_argument("--no-cond", action="store_true", help="skip the conditioned network and the ranking")
    ap.add_argument("--arch", choices=("net1", "net2", "net3"), default="net1",
                    help="net1: depth tokens pooled per tower + one 2D U-Net; net2: factorised (2+1)D with dense per-slice "
                         "U-Nets; net3: sparse factorised (2+1)D (depth attention + x-y convolution on occupied cells + 2D U-Net)")
    ap.add_argument("--split", choices=("showers", "events"), default="showers",
                    help="showers: whole components of 'shares a source shower' (no shower on two sides); "
                         "events: by combined event number (the first runs; about 57 %% of the held-out events then share a "
                         "shower with training)")
    ap.add_argument("--max-widths", type=int, nargs="*", default=[],
                    help="add the oracle optimum with every channel at most W layers wide, for each W")
    ap.add_argument("--test", action="store_true", help="evaluate the locked test split (only for the final comparison)")
    ap.add_argument("--extra", nargs="*", default=[], help="explicit partitions LABEL=w1,w2,... (widths summing to 60)")
    ap.add_argument("--threshold-mip", type=float, default=0.0,
                    help="readout threshold per (tower, channel) in MIP (1 MIP = 0.675 MeV, the most probable muon cell energy)")
    ap.add_argument("--tag", default="", help="suffix of the results directory (runs that share checkpoints)")
    ap.add_argument("--synth", type=int, default=0,
                    help="new A+B pairs of training showers added to every epoch (0: only the combined training events)")
    a = ap.parse_args()
    name = a.dataset
    sfx = (("" if a.epochs == 8 else f"_e{a.epochs}") + ("" if a.arch == "net1" else f"_{a.arch}")
           + ("" if a.split == "events" else "_gs") + (f"_synth{a.synth}" if a.synth else "")
           + (f"_thr{a.threshold_mip:g}mip" if a.threshold_mip else ""))
    make = {"net1": ReadoutSegNet, "net2": lambda: FactorisedSegNet(widths=(32, 64, 128)), "net3": SparseFactorisedSegNet}[a.arch]
    out = RESULTS / f"models_{name}{sfx}{a.tag}"
    out.mkdir(parents=True, exist_ok=True)
    ckpt = CACHE / "readout_models" / name
    ckpt.mkdir(parents=True, exist_ok=True)

    c = load_cells(name)
    store = tr.CellStore(c)
    ov_class = np.minimum(c["overlap"], 40)
    if a.split == "events":
        split = towers.split_of(c["event_number"])
    else:
        evn, sa, sb = sh.event_showers(name)
        if not np.array_equal(evn, c["event_number"]):
            raise ValueError("event order of the shower table and the cells differ")
        split, st = sh.grouped_split(sa, sb, cls=ov_class)
        log(f"{name}: grouped split, {st}; held-out events sharing a training shower: "
            f"val_opt {sh.shared_shower_fraction(split, sa, sb, 1):.3f}, test {sh.shared_shower_fraction(split, sa, sb, 2):.3f}")
    ids = {s: torch.as_tensor(np.flatnonzero(split == i), device="cuda") for i, s in enumerate(("train", "val", "test"))}
    log(f"{name}: events train {len(ids['train'])}, val_opt {len(ids['val'])}, test {len(ids['test'])}")
    for i, s_ in enumerate(("train", "val_opt", "test")):
        log(f"  {s_:7s} overlap classes 0/10/20/30/40+: {[int(((ov_class == v) & (split == i)).sum()) for v in (0, 10, 20, 30, 40)]}")
    if a.synth:
        train_store = sh.ShowerStore(c, sa, sb, split, n_synth=a.synth)
        log(f"  showers: {train_store.check}; training pool {len(train_store.pool)} showers, "
            f"{len(train_store.base)} combined + {a.synth} new pairs per epoch")
        train_ids = torch.arange(len(train_store.base) + a.synth, device="cuda")
    else:
        train_store, train_ids = store, ids["train"]
    store.threshold = train_store.threshold = a.threshold_mip * 0.675e-3
    class_w = np.array([(ov_class == v).mean() for v in (0, 10, 20, 30, 40)])

    # partitions chosen on train + val_opt with the oracle
    Wm, o60, o1 = oracle_events(name, c["event_number"])
    tv = split < 2
    W_tv = Wm[tv].mean(0)
    cell_tv = tv[c["ev"]]
    profile = np.bincount(c["k"][cell_tv].astype(np.int64), weights=(c["ea"] + c["eb"])[cell_tv], minlength=L)
    named = {
        "every layer (C = 60)": np.arange(L + 1),
        "oracle optimum (DP)": pt.optimal_partitions(W_tv, L, 13)[13][1],
        "optimum, widths <= 10 (A)": pt.optimal_partitions(W_tv, L, 13, allowed_widths=range(1, 11))[13][1],
        "optimum, widths 2/3/8 (B)": pt.optimal_partitions(W_tv, L, 13, allowed_widths={2, 3, 8})[13][1],
        "equal energy quantiles": pt.equal_quantiles(profile / profile.sum(), 13),
        "near uniform": pt.near_uniform(L, 13),
        "ePIC readout, 7 segments": pt.cuts_from_widths([5, 5, 10, 10, 10, 10, 10]),
    }
    short = dict(zip(["every", "dp", "A", "B", "quantile", "uniform", "epic7"], named))
    if a.partitions is not None:                       # an empty list keeps only the --max-widths partitions
        named = {short[k]: named[short[k]] for k in a.partitions}
    for spec_ in a.extra:
        lab, ws = spec_.rsplit("=", 1)
        widths_ = [int(x) for x in ws.split(",")]
        if sum(widths_) != L or min(widths_) < 1:
            raise ValueError(f"widths of {lab} do not make a partition of {L} layers")
        named[lab] = pt.cuts_from_widths(widths_)
    for W in a.max_widths:
        label = "optimum, widths <= 10 (A)" if W == 10 else f"optimum, widths <= {W}"
        named[label] = pt.optimal_partitions(W_tv, L, 13, allowed_widths=range(1, W + 1))[13][1]
    val_np = np.flatnonzero(split == 1)
    eta_val = {k: eta_of(Wm[val_np], o60[val_np], o1[val_np], v) for k, v in named.items()}
    for k, v in named.items():
        log(f"  {k:28s} widths {np.diff(v).tolist()}  oracle eta(val_opt) {eta_val[k]:.4f}")

    def get_model(tag, sampler, seed):
        path = ckpt / f"{tag}{sfx}_seed{seed}.pt"
        if path.exists():
            model = make().cuda()
            model.load_state_dict(torch.load(path, map_location="cuda"))
            model.eval()
            return model, json.loads(path.with_suffix(".json").read_text())
        t0 = time.time()
        retried = []
        for attempt in range(3):              # a run whose loss jumps by more than 0.05 is retrained with another seed
            run_seed = seed + 100 * attempt
            torch.manual_seed(1000 + run_seed)
            model = make().cuda()
            log(f"  training {tag}, seed {seed}" + (f" (retry with seed {run_seed})" if attempt else ""))
            hist = tr.train(model, train_store, train_ids, sampler, epochs=a.epochs, seed=run_seed, log=log)
            jump = float(max(np.diff(hist), default=0.0))
            if jump <= 0.05:
                break
            retried.append({"seed": run_seed, "max_loss_increase": jump})
            log(f"  {tag}: loss jumped by {jump:.3f} (unstable), retraining")
        torch.save(model.state_dict(), path)
        info = {"loss_per_epoch": hist, "seconds": time.time() - t0, "lr": 3e-4, "seed_used": run_seed,
                "max_loss_increase": jump, "unstable_attempts": retried}
        path.with_suffix(".json").write_text(json.dumps(info))
        return model, info

    # specialists
    rows, per_event = [], {}
    for label, cuts in named.items():
        tag = "spec_" + "".join(ch if ch.isalnum() else "_" for ch in label).strip("_").lower()
        for seed in range(a.seeds):
            model, info = get_model(tag, lambda rng, cuts=cuts: cuts, seed)
            m = tr.evaluate(model, store, ids["val"], cuts)
            per_event[(label, seed)] = m
            ov_val = ov_class[ids["val"].cpu().numpy()]
            by_class = {f"mae_layer_ov{v}": m["mae_layer"][ov_val == v].mean() for v in (0, 10, 20, 30, 40)}
            by_class["mae_layer_filemix"] = float(sum(w * by_class[f"mae_layer_ov{v}"] for w, v in zip(class_w, (0, 10, 20, 30, 40))))
            rows.append(dict(model="specialist", partition=label, seed=seed, C=len(cuts) - 1, widths=" ".join(map(str, np.diff(cuts))),
                             oracle_eta_val=eta_val[label], train_seconds=info["seconds"], final_loss=info["loss_per_epoch"][-1],
                             unstable=bool(info.get("max_loss_increase", 0.0) > 0.05), **summarise(m), **by_class))
            log(f"  {label:28s} seed {seed}: per-layer MAE {rows[-1]['mae_layer']:.4f} (file class mix {by_class['mae_layer_filemix']:.4f}; "
                f"by overlap class {' '.join(f'{by_class[k]:.3f}' for k in list(by_class)[:5])}), channel MAE {rows[-1]['mae_channel']:.4f}, "
                f"median |E_A error| {rows[-1]['ea_abs_median']:.4f}, floor {rows[-1]['floor_layer']:.4f}")
            del model
            torch.cuda.empty_cache()

    # the conditioned model and the ranking of random partitions
    rk, rho, rho_ci, info = None, {}, {}, {}
    if not a.no_cond:
        rk, rho, rho_ci, info = ranking(a, get_model, store, ids, named, Wm, o60, o1, val_np, per_event)
    import pandas as pd
    comps, seed_spread, test_rows, spec, best13 = compare(a, named, per_event, rows, get_model, store, ids)
    spec.to_csv(out / "specialists_val.csv", index=False, float_format="%.6g")
    if rk is not None:
        rk.to_csv(out / "conditioned_val.csv", index=False, float_format="%.6g")
    pd.DataFrame(comps).to_csv(out / "paired_val.csv", index=False, float_format="%.6g")
    pd.DataFrame(test_rows).to_csv(out / "test_once.csv", index=False, float_format="%.6g")
    summary = {"dataset": name, "epochs": a.epochs, "arch": a.arch, "events": {k: int(len(v)) for k, v in ids.items()},
               "partitions": {k: np.diff(v).tolist() for k, v in named.items()}, "oracle_eta_val": eta_val,
               "spearman_conditioned": rho, "spearman_ci": rho_ci, "seed_spread_mae_layer": seed_spread,
               "best_13_on_val": best13, "conditioned_training": info}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    figure(out, name, rk, spec)
    log(f"written to {out}")


def ranking(a, get_model, store, ids, named, Wm, o60, o1, val_np, per_event):
    cond, info = get_model("cond13", lambda rng: pt.cuts_from_widths(tr.random_widths(rng, 13)), 0)
    rng = np.random.default_rng(777)
    rand = [pt.cuts_from_widths(tr.random_widths(rng, 13)) for _ in range(a.random)]
    rank_rows = []
    cand = [(k, v) for k, v in named.items() if len(v) == 14] + [(f"random {i}", v) for i, v in enumerate(rand)]
    for label, cuts in cand:
        m = tr.evaluate(cond, store, ids["val"], cuts)
        if not label.startswith("random"):
            per_event[(label, "cond")] = m
        rank_rows.append(dict(partition=label, widths=" ".join(map(str, np.diff(cuts))),
                              oracle_eta_val=eta_of(Wm[val_np], o60[val_np], o1[val_np], cuts), **summarise(m)))
    import pandas as pd
    from scipy.stats import spearmanr
    rk = pd.DataFrame(rank_rows)
    rho = {mtr: spearmanr(rk.oracle_eta_val, rk[mtr]).statistic for mtr in ("mae_layer", "mae_channel", "ea_abs_median")}
    boot = np.random.default_rng(1)
    rho_ci = {}
    for mtr in rho:
        bs = [spearmanr(*rk.sample(len(rk), replace=True, random_state=int(boot.integers(1 << 31)))[["oracle_eta_val", mtr]].to_numpy().T).statistic
              for _ in range(500)]
        rho_ci[mtr] = (float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975)))
    log(f"  conditioned model on {len(cand)} partitions: Spearman(oracle eta, metric) " +
        ", ".join(f"{k} {v:.3f} [{rho_ci[k][0]:.3f}, {rho_ci[k][1]:.3f}]" for k, v in rho.items()))

    return rk, rho, rho_ci, info


def compare(a, named, per_event, rows, get_model, store, ids):
    import pandas as pd
    # paired comparisons of specialists on val_opt (mean over the seeds of the per-event metric)
    def avg(label, key):
        return np.mean([per_event[(label, s)][key] for s in range(a.seeds)], axis=0)
    comps = []
    ref = "every layer (C = 60)"
    if ref not in named:
        ref = next(iter(named))
    for label in named:
        if label == ref:
            continue
        for key in ("mae_layer", "mae_channel"):
            d, lo, hi = paired(avg(label, key), avg(ref, key))
            comps.append(dict(a=label, b=ref, metric=key, mean_diff=d, ci_lo=lo, ci_hi=hi))
        d, lo, hi = paired(np.abs(avg(label, "ea_rel")), np.abs(avg(ref, "ea_rel")))
        comps.append(dict(a=label, b=ref, metric="abs_ea_rel", mean_diff=d, ci_lo=lo, ci_hi=hi))
    dp = "oracle optimum (DP)"
    if dp in named:
        for label, cuts in named.items():
            if label not in (dp, ref) and len(cuts) == 14:
                d, lo, hi = paired(avg(label, "mae_layer"), avg(dp, "mae_layer"))
                comps.append(dict(a=label, b=dp, metric="mae_layer", mean_diff=d, ci_lo=lo, ci_hi=hi))
    pairs = [(x, y) for x, y in (("oracle optimum (DP)", "near uniform"), ("oracle optimum (DP)", "optimum, widths 2/3/8 (B)"),
                 ("oracle optimum (DP)", "optimum, widths <= 10 (A)"), ("oracle optimum (DP)", "equal energy quantiles"),
                 ("optimum, widths 2/3/8 (B)", "near uniform")) if x in named and y in named]
    for x, y in pairs:
        d, lo, hi = paired(avg(x, "mae_layer"), avg(y, "mae_layer"))
        comps.append(dict(a=x, b=y, metric="mae_layer", mean_diff=d, ci_lo=lo, ci_hi=hi))
    seed_spread = {label: float(np.std([per_event[(label, s)]["mae_layer"].mean() for s in range(a.seeds)], ddof=1))
                   for label in named} if a.seeds > 1 else {}

    # the locked test split, once
    spec = pd.DataFrame(rows)
    best13 = spec[spec.C == 13].groupby("partition").mae_layer.mean().idxmin() if (spec.C == 13).any() else ref
    test_rows = []
    for label in (dict.fromkeys([x for x in (ref, best13, "near uniform") if x in named]) if a.test else []):
        tag = "spec_" + "".join(ch if ch.isalnum() else "_" for ch in label).strip("_").lower()
        for seed in range(a.seeds):
            model, _ = get_model(tag, None, seed)
            m = tr.evaluate(model, store, ids["test"], named[label])
            test_rows.append(dict(partition=label, seed=seed, **summarise(m)))
    log("  test (once): " + "; ".join(f"{r['partition']} s{r['seed']}: {r['mae_layer']:.4f}" for r in test_rows))

    return comps, seed_spread, test_rows, spec, best13


def figure(out, name, rk, spec):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    if rk is not None and len(rk):
        ranking_figure(out, name, rk, plt)
    specialists_figure(out, name, spec, plt)


def ranking_figure(out, name, rk, plt):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    r = rk[rk.partition.str.startswith("random")]
    n = rk[~rk.partition.str.startswith("random")]
    for ax, mtr, lab in ((axs[0], "mae_layer", "per-layer MAE (conditioned network)"), (axs[1], "ea_abs_median", "median |E_A error| (conditioned network)")):
        ax.scatter(r.oracle_eta_val, r[mtr], s=10, color="0.6", label="random 13-channel partitions")
        for (_, row), mk, col in zip(n.iterrows(), "oDsv^P", ("#0072B2", "#009E73", "#D55E00", "#CC79A7", "#E69F00", "#56B4E9")):
            ax.scatter(row.oracle_eta_val, row[mtr], s=46, marker=mk, color=col, edgecolor="white", linewidth=0.6, label=row.partition, zorder=3)
        ax.set(xlabel="oracle η on val_opt", ylabel=lab)
    axs[0].legend(fontsize=7, frameon=False)
    fig.suptitle(f"{name}: network error against the oracle (val_opt)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "network_vs_oracle.png", dpi=150)
    plt.close(fig)


def specialists_figure(out, name, spec, plt):
    spec = spec[~spec.unstable] if "unstable" in spec else spec
    g = spec.groupby("partition").agg(mae=("mae_layer", "mean"), se=("mae_layer_se", "mean"), floor=("floor_layer", "mean"), C=("C", "first"))
    g = g.sort_values("mae")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = np.arange(len(g))
    ax.barh(y, g.mae, xerr=g.se, color="#0072B2", height=0.55, label="specialist network (mean of seeds)")
    ax.scatter(g.floor, y, color="#D55E00", marker="|", s=200, label="floor: perfect channel-level prediction", zorder=3)
    ax.set_yticks(y, [f"{p} (C = {int(c)})" for p, c in zip(g.index, g.C)])
    ax.invert_yaxis()
    ax.set(xlabel="per-layer MAE on val_opt (lower is better)", title=f"{name}: specialists")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "specialists.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
