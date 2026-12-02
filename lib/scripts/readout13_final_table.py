"""Particle issue #3, the final comparison on the test pairs: the old architecture (retrained baseline at 60 layers;
fine-tuned to a 13-channel readout) against the x-y networks on the same readouts, for segmentation, momentum and
polar angle.

Rows per task: the retrained baseline at 60 layers; the old architecture fine-tuned per partition on hw best #1 and on
DP <= 6; the x-y network with shared filters and with per-channel filters on both partitions; for context the x-y
network on the 60 layers. Metrics:
- segmentation: MAE_w60 (mean over the events; seeds averaged per event) and, on the events whose showers share a
  tower, the median |E_A_hat / E_A - 1| (per seed, then the mean over the seeds);
- momentum: sigma68 = (q84 - q16) / 2 of p_hat / p - 1; angle: the same of theta_hat - theta in mrad.
Delta % = (row - reference) / reference, with a paired bootstrap 95 % interval over the events (segmentation) or over
the events' showers (momentum, angle; both showers of an event resampled together). References: the baseline, and for
the x-y rows the old architecture on the same readout. Parameters and predictions per second from speed.csv
(readout13_speed.py).

    python lib/scripts/readout13_final_table.py
Output: lib/readout/results/readout13/<set>/final_table.md and .csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

LIB = Path(__file__).resolve().parents[1]
RES = LIB / "readout" / "results" / "readout13"
SET = "pp_k0.2"
REF, HW1, DP6 = "60 layers (reference)", "hw best #1", "DP widths <= 6"
N_BOOT = 2000
SEEDS3 = (0, 1, 2)

# (row label, partition label, readout shown, list of (folder, seed key)); "same readout" reference row label or None
SEG = [
    ("baseline: old architecture, retrained", REF, "60 layers", [(f"frozen_test_final_s{s}", f"seed{s}") for s in SEEDS3], None),
    ("old architecture, fine-tuned", HW1, "hw#1", [("frozen_test_final_ft_hw_best_1", f"seed{s}") for s in SEEDS3], None),
    ("old architecture, fine-tuned", DP6, "DP ≤ 6", [("frozen_test_final_ft_dp_widths_6", f"seed{s}") for s in SEEDS3], None),
    ("x-y, shared filters", HW1, "hw#1", [("arch_xyclsz3_only_hw_best_1_seed0_cont4_final_test", "seed0")], 1),
    ("x-y, shared filters", DP6, "DP ≤ 6", [("arch_xyclsz3_only_dp_w6_seed0_cont4_final_test", "seed0")], 2),
    ("x-y, per-channel filters", HW1, "hw#1", [("arch_xyclsz4_from3_hw_best_1_seed0_cont4_final_test", "seed0")], 1),
    ("x-y, per-channel filters", DP6, "DP ≤ 6", [("arch_xyclsz4_from3_dp_w6_seed0_cont4_final_test", "seed0")], 2),
    ("context: x-y, shared filters", REF, "60 layers", [("arch_xyclsz3_only_60layers_seed0_cont4_final_test", "seed0")], None),
]


def reg_rows(task):
    old = "energyft" if task == "energy" else "angleft"
    key = f"{task}_absolute"
    return [
        ("baseline: old architecture, retrained", REF, "60 layers", "frozen_test_final_angle_energy", key, None),
        ("old architecture, fine-tuned", HW1, "hw#1", f"frozen_test_final_{old}_hw_best_1", key, None),
        ("old architecture, fine-tuned", DP6, "DP ≤ 6", f"frozen_test_final_{old}_dp_widths_6", key, None),
        ("x-y, shared filters", HW1, "hw#1", f"arch_xyreg_{task}_hw_best_1_seed0_cont4_test", f"{task}_xy", 1),
        ("x-y, shared filters", DP6, "DP ≤ 6", f"arch_xyreg_{task}_dp_w6_seed0_cont4_test", f"{task}_xy", 2),
        ("x-y, per-channel filters", HW1, "hw#1", f"arch_xyreg4_{task}_hw_best_1_seed0_cont4_test", f"{task}_xy", 1),
        ("x-y, per-channel filters", DP6, "DP ≤ 6", f"arch_xyreg4_{task}_dp_w6_seed0_cont4_test", f"{task}_xy", 2),
        ("context: x-y, shared filters", REF, "60 layers", f"arch_xyreg_{task}_60layers_seed0_cont4_test", f"{task}_xy", None),
    ]


def rel_ci(stat, ref_stat, idx):
    """Delta % and its bootstrap interval; stat(ix) -> value of the row on the resampled index."""
    v, r = stat(slice(None)), ref_stat(slice(None))
    bs = np.array([(stat(i) - ref_stat(i)) / ref_stat(i) for i in idx]) * 100
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return 100 * (v - r) / r, lo, hi


def segmentation(rng):
    base = np.load(RES / SET / "frozen_test_final_s0" / "per_event.npz")
    pair, shared = base["pair"], ~base["control"].astype(bool)
    idx = rng.integers(0, len(pair), (N_BOOT, len(pair)))
    rows, data = [], []
    for name, lab, shown, runs, same in SEG:
        m60, rel = [], []
        try:
            for folder, key in runs:
                z = np.load(RES / SET / folder / "per_event.npz")
                assert np.array_equal(z["pair"], pair), folder
                m60.append(z[f"{lab}|{key}|mae_w60"])
                rel.append(z[f"{lab}|{key}|rel_A"])
        except FileNotFoundError as e:
            print(f"missing: {e.filename}", file=sys.stderr)
            data.append(None)
            continue
        m = np.mean(m60, 0)
        e_split = float(np.mean([np.median(np.abs(r[shared])) for r in rel]))
        data.append(m)
        row = dict(task="segmentation", model=name, readout=shown, metric="MAE_w60", value=float(m.mean()),
                   energy_split_shared=e_split, seeds=len(runs), same=same)
        rows.append(row)
    base_m = data[0]
    for k, (row, m) in enumerate(zip(rows, [d for d in data if d is not None])):
        if k:                                                     # the first row is the baseline itself
            row["d_base"], row["d_base_lo"], row["d_base_hi"] = rel_ci(lambda i: m[i].mean(), lambda i: base_m[i].mean(), idx)
        if row["same"] is not None and data[row["same"]] is not None:
            ref = data[row["same"]]
            row["d_same"], row["d_same_lo"], row["d_same_hi"] = rel_ci(lambda i: m[i].mean(), lambda i: ref[i].mean(), idx)
    return rows


def s68(v):
    q16, q84 = np.quantile(v, [0.16, 0.84], axis=-1)
    return (q84 - q16) / 2


def regression(task, rng):
    rows, data = [], []
    ev0 = isb0 = None
    for name, lab, shown, folder, key, same in reg_rows(task):
        try:
            z = np.load(RES / SET / folder / "per_particle.npz")
        except FileNotFoundError as e:
            print(f"missing: {e.filename}", file=sys.stderr)
            data.append(None)
            continue
        ev, isb = z[f"{key}|event"], z[f"{key}|is_b"]
        if ev0 is None:
            ev0, isb0, truth0 = ev, isb, z[f"{key}|truth"]
        assert np.array_equal(ev, ev0) and np.array_equal(isb, isb0), folder
        assert np.allclose(z[f"{key}|truth"], truth0, rtol=1e-9), folder
        err = z[f"{lab}|{key}|seed0|err"]
        data.append(err)
        rows.append(dict(task=task, model=name, readout=shown, metric="sigma68 (relative)" if task == "energy" else "sigma68 (mrad)",
                         value=float(s68(err)), median=float(np.median(err)), seeds=1, same=same))
    n_ev = len(ev0) // 2                                          # rows: event, then A and B (sorted by event, is_b)
    pick = rng.integers(0, n_ev, (N_BOOT, n_ev))
    idx = [np.stack([2 * p, 2 * p + 1], 1).reshape(-1) for p in pick]
    base = data[0]
    for k, (row, err) in enumerate(zip(rows, [d for d in data if d is not None])):
        if k:                                                     # the first row is the baseline itself
            row["d_base"], row["d_base_lo"], row["d_base_hi"] = rel_ci(lambda i: s68(err[i]), lambda i: s68(base[i]), idx)
        if row["same"] is not None and data[row["same"]] is not None:
            ref = data[row["same"]]
            row["d_same"], row["d_same_lo"], row["d_same_hi"] = rel_ci(lambda i: s68(err[i]), lambda i: s68(ref[i]), idx)
    return rows


def main():
    rng = np.random.default_rng(0)
    rows = segmentation(rng) + regression("energy", rng) + regression("angle", rng)
    df = pd.DataFrame(rows)
    speed = RES / SET / "speed.csv"
    if speed.exists():
        sp = pd.read_csv(speed)
        def look(task, model):  # noqa: E301
            t = "segmentation" if task == "segmentation" else "energy/angle"
            if model.startswith(("baseline", "old")):
                s = sp[sp.network.str.startswith("old") & (sp.task == task)]
            else:
                s = sp[(sp.task == t) & sp.network.str.contains("per-channel" if "per-channel" in model else "shared")]
            if not len(s):
                return np.nan, np.nan
            # the x-y speed is measured on hw best #1 (13 channels); on 60 layers there are more cells to process
            return int(s.parameters.iloc[0]), (np.nan if model.startswith("context") else float(s.per_second.iloc[0]))
        df["parameters"], df["per_second"] = zip(*[look(r.task, r.model) for r in df.itertuples()])
    out = RES / SET / "final_table"
    df.to_csv(out.with_suffix(".csv"), index=False, float_format="%.6g")
    fmt = lambda r, k: (f"{r[k]:+.1f} % [{r[k + '_lo']:+.1f}, {r[k + '_hi']:+.1f}]" if k in r and pd.notna(r.get(k)) else "–")  # noqa: E731
    lines = []
    for task, title, unit in (("segmentation", "Segmentation (15,000 test pairs)", "MAE_w60"),
                              ("energy", "Momentum (30,000 test showers)", "σ68 of p̂/p − 1"),
                              ("angle", "Polar angle θ (30,000 test showers)", "σ68 of θ̂ − θ (mrad)")):
        t = df[df.task == task]
        extra = " | median abs rel E_A, shared-tower events" if task == "segmentation" else ""
        lines += [f"**{title}**", "", f"| model | readout | {unit}{extra} | parameters | predictions/s | Δ vs baseline [95 %] | "
                  "Δ vs old architecture, same readout [95 %] |", "|---|---|---|" + ("---|" if extra else "") + "---|---|---|---|"]
        for r in t.to_dict("records"):
            val = f"{100 * r['value']:.2f} %" if task == "energy" else (f"{r['value']:.3f}" if task == "angle" else f"{r['value']:.4f}")
            ex = f" | {100 * r['energy_split_shared']:.1f} %" if task == "segmentation" else ""
            par = f"{r['parameters'] / 1e6:.2f} M" if pd.notna(r.get("parameters")) else "–"
            ps = f"{r['per_second']:,.0f}" if pd.notna(r.get("per_second")) else "–"
            lines.append(f"| {r['model']} | {r['readout']} | {val}{ex} | {par} | {ps} | {fmt(r, 'd_base')} | {fmt(r, 'd_same')} |")
        lines.append("")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
