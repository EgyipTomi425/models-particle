"""Particle issue #3: all criteria for every candidate partition that has a network result, in one table.

Columns (each from its own study; empty where that study has not run the partition):
- eta_val: overlap oracle on the combined p+p set (val_opt of the grouped split);
- cost_pairs_T0 / cost_pairs_T0.25: oracle cost on 0-80 GeV/c proton pairs without and with a 0.25 MIP readout threshold
  (results/oracle_threshold/pairs_proton/W_mean.npz);
- seg: segmentation network (net3 + new pairs, grouped split, val_opt per-layer MAE): mean, spread and number of seeds;
- seg_thr: the same with a 0.25 MIP threshold (on the energy read out; lost = share not read out);
- seg_pairs: segmentation network on 0-80 GeV/c proton pairs;
- seg_pion: segmentation network on the combined pion set;
- energy_loss, energy_w68_40_80: single-shower momentum (proton), validation loss and resolution at 40-80 GeV/c;
- cond_B: the partition-conditioned network on val_opt half B.

    python lib/scripts/readout_summary.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))

from lib.readout import partitions as pt  # noqa: E402
from lib.readout import showers as sh  # noqa: E402

RES = HERE.parents[1] / "readout" / "results"
CACHE = HERE.parents[1] / "cache"
L = 60


def specialists(pattern, value="mae_layer"):
    frames = []
    for d in sorted(RES.glob(pattern)):
        f = d / "specialists_val.csv"
        if f.exists():
            frames.append(pd.read_csv(f))
    if not frames:
        return {}
    t = pd.concat(frames).drop_duplicates(subset=["widths", "seed"])
    if "unstable" in t:
        t = t[~t.unstable.astype(bool)]
    out = {}
    for w, g in t.groupby("widths"):
        out[w] = dict(mean=g[value].mean(), sd=g[value].std(ddof=1) if len(g) > 1 else np.nan, n=len(g),
                      lost=g["lost"].mean() if "lost" in g else np.nan, label=g.partition.iloc[0])
    return out


def main():
    _, _, flat = pt.intervals(L)
    cost = lambda W, cuts: float(W[flat[cuts[:-1], cuts[1:]]].sum())  # noqa: E731
    # oracle on the combined set (val_opt), and on pairs
    name = "combined_20k_v3_coords"
    z = np.load(CACHE / f"readout_{name}.npz")
    c = np.load(CACHE / f"readout_cells_{name}.npz")
    evn, sa, sb = sh.event_showers(name)
    split, _ = sh.grouped_split(sa, sb, cls=np.minimum(c["overlap"], 40))
    pos = np.searchsorted(z["event_number"], evn)
    v = split == 1
    Wv, o60, o1 = z["Wm"][pos][v].mean(0), z["O60_direct"][pos][v].mean(), z["O1_direct"][pos][v].mean()
    Wp = np.load(RES / "oracle_threshold" / "pairs_proton" / "W_mean.npz") if (RES / "oracle_threshold" / "pairs_proton" / "W_mean.npz").exists() else None
    crit = {
        "seg": specialists("models_combined_20k_v3_coords_net3_gs_synth15000"),
        "seg_thr": specialists("models_combined_20k_v3_coords_net3_gs_synth15000_thr0.25mip*"),
        "seg_pion": specialists("models_combined_20k_v3_coords_pion_net3_gs_synth15000*"),
        "seg_pairs": specialists("models_pairs_proton_0_80"),
    }
    for extra in ("_seeds", "_maxwidth", "_w6seeds", "_w8seeds"):
        for w, r in specialists(f"models_combined_20k_v3_coords_net3_gs_synth15000{extra}").items():
            crit["seg"].setdefault(w, r)
    # the comparison over all checkpoints (scripts/readout_compare.py) is the authoritative source when it exists
    cmp_file = RES / "compare_combined_20k_v3_coords_net3_gs_synth15000_val" / "checkpoints.csv"
    if cmp_file.exists():
        t = pd.read_csv(cmp_file)
        crit["seg"] = {w: dict(mean=g.mae_layer.mean(), sd=g.mae_layer.std(ddof=1) if len(g) > 1 else np.nan, n=len(g),
                               label=g.partition.iloc[0], ea=g.ea_abs_median.mean()) for w, g in t.groupby("widths")}
        frames = []
    else:
        frames = []
    for d in sorted(RES.glob("models_combined_20k_v3_coords_net3_gs_synth15000*")) if not cmp_file.exists() else []:
        if "thr" in d.name:
            continue
        f = d / "specialists_val.csv"
        if f.exists():
            frames.append(pd.read_csv(f))
    if frames:
        t = pd.concat(frames).drop_duplicates(subset=["widths", "seed"])
        crit["seg"] = {w: dict(mean=g.mae_layer.mean(), sd=g.mae_layer.std(ddof=1) if len(g) > 1 else np.nan, n=len(g),
                               label=g.partition.iloc[0]) for w, g in t.groupby("widths")}
    energy = {}
    for d in sorted(RES.glob("energy_proton*")):
        f = d / "partitions_val.csv"
        if f.exists():
            for r in pd.read_csv(f).itertuples():
                energy[r.widths] = dict(loss=r.loss_val, w68=0.5 * (r.w68_40_60 + r.w68_60_80), label=r.partition)
    cond = {}
    f = RES / "search_combined_20k_v3_coords_net3_synth15000" / "candidates.csv"
    if f.exists():
        cond = pd.read_csv(f).drop_duplicates("widths").set_index("widths").mae_B.to_dict()
    keys = set().union(*[set(x) for x in crit.values()], set(energy))
    rows = []
    for w in keys:
        cuts = np.concatenate([[0], np.cumsum([int(x) for x in w.split()])])
        lab = next((x[w]["label"] for x in crit.values() if w in x), energy.get(w, {}).get("label", ""))
        row = dict(partition=lab, widths=w if len(cuts) < 30 else "60 x 1", C=len(cuts) - 1,
                   eta_val=(cost(Wv, cuts) - o60) / (o1 - o60))
        if Wp is not None:
            row["cost_pairs_T0"] = cost(Wp["0-80__0.0"], cuts)
            row["cost_pairs_T0.25"] = cost(Wp["0-80__0.25"], cuts)
        for k, x in crit.items():
            if w in x:
                row[k] = x[w]["mean"]
                row[f"{k}_sd"] = x[w].get("sd", np.nan)
                row[f"{k}_n"] = x[w]["n"]
                if k == "seg_thr":
                    row["lost_thr"] = x[w].get("lost", np.nan)
        if w in energy:
            row["energy_loss"], row["energy_w68_40_80"] = energy[w]["loss"], energy[w]["w68"]
        if w in cond:
            row["cond_B"] = cond[w]
        rows.append(row)
    t = pd.DataFrame(rows).sort_values(["C", "seg"], ascending=[False, True])
    t.to_csv(RES / "summary_partitions.csv", index=False, float_format="%.5g")
    figure(t)
    with pd.option_context("display.width", 300, "display.max_columns", 40, "display.max_colwidth", 34):
        print(t.round(4).to_string(index=False))


def figure(t):
    """Width-limited family: the network, the oracle on the combined set and on 0-80 GeV/c pairs against W."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fam = t[t.partition.astype(str).str.startswith("optimum, widths <=") | (t.partition == "oracle optimum (DP)")].copy()
    fam["W"] = [max(int(x) for x in w.split()) for w in fam.widths]
    fam = fam.sort_values("W")
    every = t[t.C == 60]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    if "seg" in fam:
        fam_seg = fam[fam.seg.notna()]
        axs[0].errorbar(fam_seg.W, fam_seg.seg, yerr=fam_seg.get("seg_sd"), marker="o", ms=4, color="#0072B2", capsize=3,
                        label="13 channels")
        if len(every) and "seg" in every:
            m, sd = float(every.seg.iloc[0]), float(every.seg_sd.iloc[0]) if "seg_sd" in every else 0.0
            axs[0].axhspan(m - (sd if np.isfinite(sd) else 0), m + (sd if np.isfinite(sd) else 0), color="#999999", alpha=0.3,
                           label="all 60 layers (mean +- sd over seeds)")
        for x, y, n in zip(fam_seg.W, fam_seg.seg, fam_seg.get("seg_n", [1] * len(fam_seg))):
            axs[0].annotate(f"{int(n)}", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7, color="#555555")
        axs[0].set(xlabel="maximum channel width W (layers)", ylabel="per-layer MAE (val_opt), segmentation network",
                   title="network (numbers: seeds)")
        axs[0].legend(frameon=False, fontsize=7)
    axs[1].plot(fam.W, fam.eta_val, marker="o", ms=4, color="#999999")
    axs[1].set(xlabel="maximum channel width W (layers)", ylabel="oracle eta (combined p+p, val_opt)", title="oracle, 0-20 GeV/c")
    if "cost_pairs_T0" in fam:
        axs[2].plot(fam.W, fam.cost_pairs_T0, marker="o", ms=4, color="#009E73", label="no threshold")
        axs[2].plot(fam.W, fam["cost_pairs_T0.25"], marker="s", ms=4, color="#E69F00", label="threshold 0.25 MIP")
        axs[2].set(xlabel="maximum channel width W (layers)", ylabel="oracle cost (0-80 GeV/c proton pairs)", title="oracle, 0-80 GeV/c")
        axs[2].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(RES / "summary_width_family.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
