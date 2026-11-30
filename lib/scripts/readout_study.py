"""Particle issue #3, step 1 (no network): the overlap oracle of the layer partitions, for the combined A+B datasets.

For every dataset:
- the per-event interval costs W_m(i, j) on the GPU (lib/readout/oracle.py), cross-checked on the CPU;
- the exact optimum for every number of channels C = 1..60 (dynamic programme, lib/readout/partitions.py);
- the baselines named in the issue and the current ePIC readout (7 and 8 segments) for reference;
- hardware constraints A (at most 10 layers per channel) and B (widths 2, 3, 8; all 90 090 orderings evaluated);
- all 1 119 487 075 980 partitions into 13 channels on the GPU (lib/readout/exhaustive.py): exact minimum, landscape;
- bootstrap stability of the optimal cuts and a held-out half;
- the overlap classes, and the control sample of events without any column shared by A and B.

Results are small files in lib/readout/results/<dataset>/; per-event costs are cached in lib/cache/.

    python lib/scripts/readout_study.py [--datasets NAME ...] [--bootstrap 500] [--no-exhaustive]
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))

import torch  # noqa: E402

from lib.readout import oracle as orc  # noqa: E402
from lib.readout import partitions as pt  # noqa: E402

L, C = orc.N_LAYERS, 13
RESULTS = HERE.parents[1] / "readout" / "results"
CACHE = HERE.parents[1] / "cache"
DEV = "cuda"
PALETTE = {"opt": "#0072B2", "A": "#009E73", "B": "#D55E00", "uniform": "#E69F00", "quantile": "#CC79A7",
           "epic": "#56B4E9", "other": "#555555"}          # Okabe-Ito (colour-blind safe)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- data --
def event_costs(name):
    """(Wm on the GPU, per-event info dict); cached in lib/cache/readout_<name>.npz."""
    path = CACHE / f"readout_{name}.npz"
    if path.exists():
        z = np.load(path)
        info = {k: z[k] for k in z.files if k != "Wm"}
        return torch.as_tensor(z["Wm"], device=DEV), info
    df, n_ab, mismatch = orc.load_combined(name)
    arr = orc.column_layer_arrays(df)
    del df
    Wm = orc.per_event_costs(arr, DEV)
    # cross-checks that need the column arrays
    I, J, flat = pt.intervals(L)
    o60 = Wm[:, torch.as_tensor(flat[np.arange(L), np.arange(1, L + 1)], device=DEV)].sum(1).cpu().numpy()
    o1 = Wm[:, int(flat[0, L])].cpu().numpy()
    rng = np.random.default_rng(1)
    evs = rng.choice(np.unique(arr["sc_event"]), min(300, len(np.unique(arr["sc_event"]))), replace=False)
    ref = orc.per_event_costs_reference(arr, evs)
    got = Wm[torch.as_tensor(evs, device=DEV)].cpu().numpy()
    info = dict(event_number=arr["event_number"], overlap=arr["overlap"], p_A=arr["p_A"], p_B=arr["p_B"], D=arr["D"],
                E_tot=arr["E_tot"], profile=arr["profile"], O60_direct=arr["O60_direct"], O1_direct=arr["O1_direct"],
                n_shared_cols=np.bincount(arr["sc_event"], minlength=len(arr["E_tot"])),
                stats=np.array([arr["n_columns"], arr["n_shared"], n_ab]), split_mismatch=np.array(mismatch),
                check_o60=np.array(np.abs(o60 - arr["O60_direct"]).max()), check_o1=np.array(np.abs(o1 - arr["O1_direct"]).max()),
                check_gpu_cpu=np.array(np.abs(ref - got).max()))
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(path, Wm=Wm.cpu().numpy(), **info)
    return Wm, info


def random_cuts(n, gen, c=C):
    inner = torch.rand((n, L - 1), generator=gen, device=DEV).argsort(1)[:, : c - 1] + 1
    inner, _ = inner.sort(1)
    return torch.cat([torch.zeros((n, 1), dtype=torch.long, device=DEV), inner,
                      torch.full((n, 1), L, dtype=torch.long, device=DEV)], 1)


# ------------------------------------------------------------- study --
def study(name, n_boot, do_exhaustive):
    out_dir = RESULTS / name
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    Wm, info = event_costs(name)
    M = Wm.shape[0]
    _, _, flat = pt.intervals(L)
    W = Wm.mean(0).cpu().numpy()
    se_W = (Wm.std(0) / math.sqrt(M)).cpu().numpy()
    O60_m = info["O60_direct"]
    O1_m = info["O1_direct"]
    O60, O1 = float(O60_m.mean()), float(O1_m.mean())
    eta = lambda o: (o - O60) / (O1 - O60)
    log(f"{name}: {M:,} events, O60 = {O60:.5f}, O1 = {O1:.5f} ({time.time() - t0:.0f} s)")

    # exact optima for every C, constrained optima for C = 13
    dp = pt.optimal_partitions(W, L, L)
    dp_max13 = -pt.optimal_partitions(-W, L, C)[C][0]
    opt_cost, opt_cuts = dp[C]
    dpA = pt.optimal_partitions(W, L, C, allowed_widths=range(1, 11))[C]
    dpB = pt.optimal_partitions(W, L, C, allowed_widths={2, 3, 8})[C]
    seqB = pt.multiset_width_sequences({2: 4, 3: 4, 8: 5})
    cutsB = torch.as_tensor(np.concatenate([np.zeros((len(seqB), 1), np.int64), np.cumsum(seqB, 1)], 1), device=DEV)
    costB = orc.evaluate(torch.as_tensor(W, device=DEV), cutsB).cpu().numpy()
    near_epic = lambda cuts: int(np.argmin(np.abs(cutsB.cpu().numpy() - cuts[None, :]).sum(1)))

    named = {
        "optimum (DP)": opt_cuts,
        "optimum, widths <= 10 (A)": dpA[1],
        "optimum, widths 2/3/8 (B)": dpB[1],
        "near uniform": pt.near_uniform(L, C),
        "equal energy quantiles": pt.equal_quantiles(info["profile"], C),
        "geometric, fine at the front (ratio 1.2)": pt.geometric(L, C, 1.2),
        "geometric, fine at the back (ratio 1/1.2)": pt.geometric(L, C, 1 / 1.2),
        "B: fine at the front (2,2,2,2,3,3,3,3,8,...)": pt.cuts_from_widths([2] * 4 + [3] * 4 + [8] * 5),
        "B: fine at the back (8,...,3,3,3,3,2,2,2,2)": pt.cuts_from_widths([8] * 5 + [3] * 4 + [2] * 4),
        "B: closest to the optimum": cutsB[near_epic(opt_cuts)].cpu().numpy(),
        "ePIC readout, 7 segments (5,5,10,10,10,10,10)": pt.cuts_from_widths([5, 5, 10, 10, 10, 10, 10]),
        "ePIC lfhcal.xml, 8 segments (5,5,5,5,10,10,10,10)": pt.cuts_from_widths([5, 5, 5, 5, 10, 10, 10, 10]),
        "one channel (C = 1)": np.array([0, L]),
        "every layer (C = 60)": np.arange(L + 1),
    }
    # per-event costs of the named partitions, paired differences to the optimum
    rows = []
    o_opt_m = Wm[:, torch.as_tensor(flat[opt_cuts[:-1], opt_cuts[1:]], device=DEV)].sum(1).cpu().numpy()
    for label, cuts in named.items():
        cuts = pt.check_partition(np.asarray(cuts), L)
        o_m = Wm[:, torch.as_tensor(flat[cuts[:-1], cuts[1:]], device=DEV)].sum(1).cpu().numpy()
        d = o_m - o_opt_m
        rows.append(dict(partition=label, C=len(cuts) - 1, widths=" ".join(map(str, np.diff(cuts))),
                         cuts=" ".join(map(str, cuts)), O=o_m.mean(), O_se=o_m.std() / math.sqrt(M), eta=eta(o_m.mean()),
                         dO_vs_optimum=d.mean(), dO_vs_optimum_se=d.std() / math.sqrt(M)))
    checks = {
        "O60 from W vs cells, max |diff|": float(info["check_o60"]),
        "O1 from W vs columns, max |diff|": float(info["check_o1"]),
        "GPU vs CPU W_m (300 events), max |diff|": float(info["check_gpu_cpu"]),
        "C = 60 partition equals O60, |diff|": abs(rows[-1]["O"] - O60),
        "C = 1 partition equals O1, |diff|": abs(rows[-2]["O"] - O1),
        "DP optimum B equals the best of the 90 090 orderings, |diff|": abs(dpB[0] - costB.min()),
        "orderings evaluated for B": int(len(seqB)),
    }

    # per-event bounds and refinement on random partitions
    gen = torch.Generator(device=DEV).manual_seed(12345)
    o60_t = torch.as_tensor(O60_m, device=DEV)[:, None]
    o1_t = torch.as_tensor(O1_m, device=DEV)[:, None]
    worst_lo, worst_hi, worst_ref = 0.0, 0.0, 0.0
    for _ in range(8):
        cuts = random_cuts(500, gen)
        o = orc.evaluate(Wm, cuts)                                         # (M, 500)
        worst_lo = max(worst_lo, float((o60_t - o).max()))
        worst_hi = max(worst_hi, float((o - o1_t).max()))
        # refinement: split one random channel of width >= 2 at a random inner point
        w = cuts[:, 1:] - cuts[:, :-1]
        ok = w >= 2
        ch = torch.multinomial(ok.float(), 1, generator=gen).squeeze(1)
        lo_c, hi_c = cuts[torch.arange(500), ch], cuts[torch.arange(500), ch + 1]
        new = lo_c + 1 + (torch.rand(500, generator=gen, device=DEV) * (hi_c - lo_c - 1)).long()
        fine = torch.sort(torch.cat([cuts, new[:, None]], 1), 1).values
        o_f = orc.evaluate(Wm, fine)
        worst_ref = max(worst_ref, float((o_f - o).max()))
    checks.update({"per event: O60 - O(P), max over 4000 random partitions (must be <= 1e-15, rounding)": worst_lo,
                   "per event: O(P) - O1, max (must be <= 1e-15, rounding)": worst_hi,
                   "per event: O(refined) - O(P), max over 4000 random refinements (must be <= 1e-15, rounding)": worst_ref})

    # bootstrap and held-out half
    gen_b = torch.Generator(device=DEV).manual_seed(2026)
    probs = torch.full((M,), 1.0 / M, dtype=torch.float64, device=DEV)
    freq = np.zeros(L + 1)
    gaps, eta_opt_b = [], []
    for b in range(n_boot):
        wts = torch.bincount(torch.multinomial(probs, M, replacement=True, generator=gen_b), minlength=M).double()
        Wb = (wts @ Wm / M).cpu().numpy()
        o60b = float(np.sum(Wb[flat[np.arange(L), np.arange(1, L + 1)]]))
        o1b = float(Wb[flat[0, L]])
        cb, cutsb = pt.optimal_partitions(Wb, L, C)[C]
        freq[cutsb[1:-1]] += 1
        gaps.append(pt.partition_cost(Wb, opt_cuts, L) - cb)
        eta_opt_b.append((cb - o60b) / (o1b - o60b))
    freq /= max(n_boot, 1)
    gaps = np.array(gaps)
    half = info["event_number"] % 2 == 0
    W_e = Wm[torch.as_tensor(half, device=DEV)].mean(0).cpu().numpy()
    W_o = Wm[torch.as_tensor(~half, device=DEV)].mean(0).cpu().numpy()
    ce, cuts_e = pt.optimal_partitions(W_e, L, C)[C]
    co, cuts_o = pt.optimal_partitions(W_o, L, C)[C]
    held = {"cuts optimised on even events": cuts_e.tolist(), "cuts optimised on odd events": cuts_o.tolist(),
            "odd events: O(cuts from even) - O(own optimum)": pt.partition_cost(W_o, cuts_e, L) - co,
            "even events: O(cuts from odd) - O(own optimum)": pt.partition_cost(W_e, cuts_o, L) - ce,
            "scale O1 - O60": O1 - O60}

    # exhaustive enumeration of all partitions into 13 channels
    exh = None
    if do_exhaustive:
        from lib.readout.exhaustive import exhaustive
        deltas = [1e-12, float(np.median(gaps)), float(np.quantile(gaps, 0.95)), 0.01 * (O1 - O60)]
        t1 = time.time()
        exh = exhaustive(pt.cost_matrix(W, L), C, opt_cost, dp_max13, opt_cost, deltas)
        exh["seconds"] = time.time() - t1
        exh["deltas"] = deltas
        checks["all partitions enumerated (must be C(59, 12))"] = exh["n"]
        checks["exhaustive minimum - DP optimum"] = exh["min"] - opt_cost
        checks["exhaustive maximum - DP maximum"] = exh["max"] - dp_max13
        log(f"{name}: all {exh['n']:,} partitions in {exh['seconds']:.0f} s; min - DP = {exh['min'] - opt_cost:.1e}")

    # overlap classes and the control sample
    cls_rows = []
    for c in np.unique(info["overlap"]):
        s = info["overlap"] == c
        o60c, o1c, ooc = O60_m[s].mean(), O1_m[s].mean(), o_opt_m[s].mean()
        cls_rows.append(dict(overlap=int(c), events=int(s.sum()), no_shared_column=float(np.mean(info["n_shared_cols"][s] == 0)),
                             O60=o60c, O1=o1c, O_optimum=ooc, eta_optimum=(ooc - o60c) / (o1c - o60c) if o1c > o60c else float("nan")))
    ctrl = info["n_shared_cols"] == 0
    far = info["D"] > 1000
    control = {"events without a shared column": int(ctrl.sum()), "fraction": float(ctrl.mean()),
               "max W_m over these events (must be 0)": float(Wm[torch.as_tensor(ctrl, device=DEV)].abs().max()) if ctrl.any() else 0.0,
               "events with D > 1000 mm": int(far.sum()),
               "of these, events with a shared column": int((far & ~ctrl).sum()),
               "events with Delta O = 0 for the optimum (O_m(P*) - O60_m <= 1e-15)": int(np.sum(o_opt_m - O60_m <= 1e-15))}

    # ------------------------------------------------------------ write --
    import pandas as pd
    pd.DataFrame(rows).to_csv(out_dir / "partitions.csv", index=False, float_format="%.6g")
    pd.DataFrame(cls_rows).to_csv(out_dir / "overlap_classes.csv", index=False, float_format="%.6g")
    I, J, _ = pt.intervals(L)
    pd.DataFrame({"i": I, "j": J, "W": W, "W_se": se_W}).to_csv(out_dir / "W.csv", index=False, float_format="%.8g")
    pd.DataFrame({"boundary": np.arange(1, L), "bootstrap_frequency": freq[1:L]}).to_csv(out_dir / "cut_frequency.csv", index=False)
    if exh is not None:
        pd.DataFrame({"O_lo": exh["edges"][:-1], "O_hi": exh["edges"][1:], "eta_lo": eta(exh["edges"][:-1]),
                      "eta_hi": eta(exh["edges"][1:]), "partitions": exh["hist"]}).to_csv(out_dir / "landscape13.csv", index=False,
                                                                                           float_format="%.8g")
    summary = {
        "dataset": name, "events": M, "columns": int(info["stats"][0]), "shared_columns": int(info["stats"][1]),
        "A+B rows split": int(info["stats"][2]),
        "A+B split: max relative difference of the source energies (only the A:B ratio is used)": float(info["split_mismatch"]), "O60": O60, "O60_se": float(O60_m.std() / math.sqrt(M)), "O1": O1,
        "O1_se": float(O1_m.std() / math.sqrt(M)),
        "optimum_by_C": {int(c): {"O": v[0], "eta": eta(v[0]), "widths": np.diff(v[1]).tolist()} for c, v in dp.items()},
        "optimum13": {"cuts": opt_cuts.tolist(), "O": opt_cost, "eta": eta(opt_cost),
                      "bootstrap_eta_mean": float(np.mean(eta_opt_b)), "bootstrap_eta_sd": float(np.std(eta_opt_b)),
                      "bootstrap_gap_median": float(np.median(gaps)), "bootstrap_gap_q95": float(np.quantile(gaps, 0.95)),
                      "bootstrap_replicates": n_boot},
        "maximum13": dp_max13, "held_out_half": held, "control": control, "checks": checks,
        "exhaustive13": None if exh is None else {"partitions": exh["n"], "min": exh["min"], "max": exh["max"],
                                                    "seconds": exh["seconds"], "deltas": exh["deltas"],
                                                    "within_delta_of_optimum": exh["near"].tolist()},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    figures(name, out_dir, summary, rows, freq, exh, info["profile"], W, eta)
    log(f"{name}: written to {out_dir} ({time.time() - t0:.0f} s)")
    return summary, W


# ------------------------------------------------------------ figures --
def figures(name, out_dir, summary, rows, freq, exh, profile, W, eta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    by = {r["partition"]: r for r in rows}

    # 1. eta of the optimum against C, with the named partitions
    Cs = sorted(summary["optimum_by_C"])
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(Cs, [summary["optimum_by_C"][c]["eta"] for c in Cs], color=PALETTE["opt"], lw=2, label="optimum for each C (DP)")
    marks = [("near uniform", "uniform", "o"), ("equal energy quantiles", "quantile", "s"),
             ("optimum, widths 2/3/8 (B)", "B", "D"), ("B: fine at the front (2,2,2,2,3,3,3,3,8,...)", "B", "v"),
             ("ePIC readout, 7 segments (5,5,10,10,10,10,10)", "epic", "^"), ("ePIC lfhcal.xml, 8 segments (5,5,5,5,10,10,10,10)", "epic", "P")]
    for lab, col, mk in marks:
        r = by[lab]
        ax.scatter(r["C"], r["eta"], color=PALETTE[col], marker=mk, s=46, zorder=3, edgecolor="white", linewidth=0.6,
                   label=lab)
    ax.set(xlabel="number of channels C", ylabel="η = (O − O60) / (O1 − O60)", xlim=(0, 61), ylim=(-0.02, 1.02),
           title=f"{name}: mixing caused by the partition")
    ax.axvline(13, color="0.75", lw=1, ls=":")
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / "eta_vs_C.png", dpi=150)
    plt.close(fig)

    # 2. channel layouts along the depth, with the mean profile and the per-layer overlap
    order = ["optimum (DP)", "optimum, widths <= 10 (A)", "optimum, widths 2/3/8 (B)", "near uniform", "equal energy quantiles",
             "ePIC lfhcal.xml, 8 segments (5,5,5,5,10,10,10,10)", "ePIC readout, 7 segments (5,5,10,10,10,10,10)"]
    fig, axs = plt.subplots(3, 1, figsize=(8, 6.2), sharex=True, gridspec_kw={"height_ratios": [3.2, 1, 1]})
    for row, lab in enumerate(order):
        cuts = np.array(list(map(int, by[lab]["cuts"].split())))
        for c in range(len(cuts) - 1):
            axs[0].barh(row, cuts[c + 1] - cuts[c], left=cuts[c], height=0.62, color="#cfe2f3" if c % 2 == 0 else "#7fb3dc",
                        edgecolor="white", linewidth=1.0)
        axs[0].text(61, row, f"η = {by[lab]['eta']:.3f}", va="center", fontsize=8)
    axs[0].set_yticks(range(len(order)), [o.replace(" (5,5,5,5,10,10,10,10)", "").replace(" (5,5,10,10,10,10,10)", "") for o in order],
                      fontsize=8)
    axs[0].invert_yaxis()
    axs[0].set_title(f"{name}: channels along the depth (alternating shades)", fontsize=10)
    axs[1].bar(np.arange(L) + 0.5, profile, width=0.9, color="0.55")
    axs[1].set_ylabel("energy\nfraction", fontsize=8)
    _, _, flat = pt.intervals(L)
    axs[2].bar(np.arange(L) + 0.5, W[flat[np.arange(L), np.arange(1, L + 1)]], width=0.9, color=PALETTE["B"])
    axs[2].set_ylabel("O60 per\nlayer", fontsize=8)
    axs[2].set_xlabel("layer (0 = front)")
    axs[2].set_xlim(0, 66)
    fig.tight_layout()
    fig.savefig(out_dir / "layouts.png", dpi=150)
    plt.close(fig)

    # 3. bootstrap frequency of each cut position
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ax.bar(np.arange(1, L), freq[1:L], width=0.85, color=PALETTE["opt"])
    for cpos in summary["optimum13"]["cuts"][1:-1]:
        ax.plot(cpos, 1.04, marker="v", color="black", ms=4)
    ax.set(xlabel="cut position (boundary before layer)", ylabel="fraction of\nbootstrap optima", ylim=(0, 1.1), xlim=(0, 60),
           title=f"{name}: 13-channel optimum, {summary['optimum13']['bootstrap_replicates']} bootstrap replicates (▼ full sample)")
    ax.title.set_fontsize(9)
    fig.tight_layout()
    fig.savefig(out_dir / "cut_stability.png", dpi=150)
    plt.close(fig)

    # 4. landscape of all partitions into 13 channels
    if exh is not None:
        fig, ax = plt.subplots(figsize=(7.5, 3.6))
        e_mid = eta(0.5 * (exh["edges"][1:] + exh["edges"][:-1]))
        ax.fill_between(e_mid, exh["hist"], step="mid", color="0.6", lw=0)
        ax.set_yscale("log")
        for lab, col in (("optimum (DP)", "opt"), ("near uniform", "uniform"), ("equal energy quantiles", "quantile"),
                         ("optimum, widths 2/3/8 (B)", "B")):
            ax.axvline(by[lab]["eta"], color=PALETTE[col], lw=1.6, label=f"{lab}: η = {by[lab]['eta']:.3f}")
        ax.set(xlabel="η of the partition", ylabel="number of partitions",
               title=f"{name}: all {exh['n']:,} partitions into 13 channels")
        ax.legend(fontsize=7.5, frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / "landscape13.png", dpi=150)
        plt.close(fig)


def comparison(results):
    """Optimum of one dataset evaluated on the others (sensitivity to the event mix), and the optima side by side."""
    import pandas as pd
    out = RESULTS / "comparison"
    out.mkdir(parents=True, exist_ok=True)
    names = list(results)
    rows = []
    for a in names:
        cuts = np.array(results[a][0]["optimum13"]["cuts"])
        for b in names:
            s, Wb = results[b]
            eta_b = (pt.partition_cost(Wb, cuts, L) - s["O60"]) / (s["O1"] - s["O60"])
            rows.append(dict(optimised_on=a, evaluated_on=b, eta=eta_b, eta_own_optimum=s["optimum13"]["eta"],
                             cuts=" ".join(map(str, cuts))))
    pd.DataFrame(rows).to_csv(out / "cross_application.csv", index=False, float_format="%.6g")
    log(f"comparison written to {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--datasets", nargs="+", default=["combined_20k_v3_coords", "combined_20k_v3_coords_pion",
                                                       "combined_20k_v3_coords_electron", "combined_20k_v3_coords_muon"])
    ap.add_argument("--bootstrap", type=int, default=500)
    ap.add_argument("--no-exhaustive", action="store_true")
    a = ap.parse_args()
    results = {n: study(n, a.bootstrap, not a.no_exhaustive) for n in a.datasets}
    if len(results) > 1:
        comparison(results)


if __name__ == "__main__":
    main()
