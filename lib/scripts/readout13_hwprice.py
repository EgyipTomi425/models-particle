"""Particle issue #3, section 5.4: the hardware price table.

For the levels 60-layer reference, the phase I winner P*_I, the optimum with at most 10 layers per channel (constraint A),
the 2/3/8-layer optimum (constraint B) and the uniform 13-channel baseline:
- the oracle O (train pairs) and eta; O is also given on the overlapping events only (O1 > 0), where eta is the same;
- MAE_w (channel truth, the issue's metric), MAE_w60 (per-cell truth), the median |E_A_hat / E_A - 1| and the median
  signed E_A_hat / E_A - 1 (response bias);
- on all val_opt events and on the Delta O = 0 control (no tower shared by A and B, i.e. O1 = 0 for the event).
Every metric is the mean over the seeds per event. The hardware price of a level is its difference to P*_I, paired over
the events, with a bootstrap 95 % interval.

    python lib/scripts/readout13_hwprice.py --folder frozen_val_hwprice \
        --levels "60 layers (reference)=identity;P*_I=3,3,...;P*_<=10=...;P*_238=...;uniform 13=5,4,..."
Output: <folder>/hwprice.md and hwprice.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

LIB = Path(__file__).resolve().parents[1]
RES = LIB / "readout" / "results" / "readout13"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", default="pp_k0.2")
    ap.add_argument("--folder", required=True, help="per_event.npz of readout13_frozen.py with the levels as partition labels")
    ap.add_argument("--levels", required=True, help="LABEL=w1,...;... in table order; the second level is P*_I")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--split-name", default="val_opt", help="the split of the folders, for the text only")
    a = ap.parse_args()
    levels = []
    for e in a.levels.split(";"):
        lab, w = e.rsplit("=", 1)
        levels.append((lab, [1] * 60 if w == "identity" else [int(x) for x in w.split(",")]))
    oz = np.load(RES / a.set / "oracle_train.npz")
    W, O60, O1 = oz["W_ov"], float(oz["O60"]), float(oz["O1"])
    f_ov = len(oz["O1_ev"]) / float((oz["O1_ev"] > 0).sum())
    zs = [np.load(RES / a.set / f / "per_event.npz") for f in a.folder.split("+")]     # folder1+folder2: merged
    for zz in zs[1:]:
        if not np.array_equal(zz["pair"], zs[0]["pair"]):
            raise ValueError("folders with other events")
    z = {k: zz[k] for zz in reversed(zs) for k in zz.files}                             # the first folder wins
    files = list(z)
    ctl = z["control"]
    rng = np.random.default_rng(0)
    n = len(ctl)
    idx_all = rng.integers(0, n, (a.n_boot, n))
    c_ids = np.flatnonzero(ctl)
    idx_ctl = c_ids[rng.integers(0, len(c_ids), (a.n_boot, len(c_ids)))]

    def per_event(lab, m):
        seeds = sorted({k.split("|")[1] for k in files if k.startswith(lab + "|seed")})
        if not seeds:
            raise KeyError(f"{lab} is not in {a.folder}")
        v = np.mean([z[f"{lab}|{s}|{m}"] for s in seeds], 0)
        return v, len(seeds)

    rows = []
    ref_lab = levels[1][0]
    for lab, w in levels:
        cuts = np.concatenate([[0], np.cumsum(w)])
        O = float(sum(W[cuts[k], cuts[k + 1]] for k in range(len(w))))
        eta = (O - O60) / (O1 - O60)
        r = dict(level=lab, widths=" ".join(map(str, w)) if len(w) < 60 else "60 x 1", O=O, O_overlapping=O * f_ov, eta=eta)
        for m in ("mae_w", "mae_w60", "rel_A"):
            v, ns = per_event(lab, m)
            r["seeds"] = ns
            for sample, sel, idx in (("all", slice(None), idx_all), ("control", ctl, idx_ctl)):
                if m == "rel_A":
                    r[f"median_abs_rel_EA_{sample}"] = float(np.nanmedian(np.abs(v[sel])))
                    r[f"bias_EA_{sample}"] = float(np.nanmedian(v[sel]))
                else:
                    r[f"{m}_{sample}"] = float(np.nanmean(v[sel]))
                if lab != ref_lab:
                    ref, _ = per_event(ref_lab, m)
                    if m == "rel_A":       # medians: |E_A_hat / E_A - 1| has a heavy tail (small E_A)
                        key = "abs_rel_EA"
                        r[f"price_{key}_{sample}"] = float(np.nanmedian(np.abs(v[sel])) - np.nanmedian(np.abs(ref[sel])))
                        bs = np.nanmedian(np.abs(v[idx]), 1) - np.nanmedian(np.abs(ref[idx]), 1)
                    else:
                        key = m
                        d = v - ref
                        r[f"price_{key}_{sample}"] = float(np.nanmean(d[sel]))
                        bs = np.nanmean(d[idx], 1)
                    r[f"price_{key}_{sample}_lo"], r[f"price_{key}_{sample}_hi"] = (float(q) for q in np.nanquantile(bs, [0.025, 0.975]))
            if m == "rel_A":            # where the showers share towers (O1 > 0)
                r["median_abs_rel_EA_overlapping"] = float(np.nanmedian(np.abs(v[~ctl])))
                # the response bias of the shower with the larger momentum: A and B are labelled at random, so the
                # signed bias of A alone averages out; the larger shower's is what migrates
                vb, _ = per_event(lab, "rel_B")
                lead = np.where(z["p_A"] >= z["p_B"], v, vb)
                r["bias_EA_overlapping"] = float(np.nanmedian(lead[~ctl]))
        rows.append(r)
    df = pd.DataFrame(rows)
    out = RES / a.set / a.folder.split("+")[0]
    df.to_csv(out / "hwprice.csv", index=False, float_format="%.6g")
    fmt = lambda r, k: (f"{r[k]:+.4f} [{r[k + '_lo']:+.4f}, {r[k + '_hi']:+.4f}]" if k in r and pd.notna(r.get(k)) else "–")  # noqa: E731
    lines = [f"Hardware price (issue section 5.4). {a.split_name}, {n:,} events ({int(ctl.sum()):,} in the control: no shared tower); "
             f"seeds per level: {', '.join(str(int(s)) for s in df.seeds)}. O and eta on the train pairs; O on the overlapping "
             f"events (O1 > 0) = O x {f_ov:.3f}. Price = level minus P*_I ({ref_lab}), paired bootstrap 95 %.", "",
             "| level | widths | O | O, overlapping | η | MAE_w | MAE_w60 | median abs rel E_A | same, overlapping events | bias of the larger shower (median Ê/E − 1), overlapping events | price MAE_w60 | price median abs rel E_A |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in df.to_dict("records"):
        lines.append(f"| {r['level']} | {r['widths']} | {r['O']:.4f} | {r['O_overlapping']:.4f} | {r['eta']:.3f} | {r['mae_w_all']:.4f} | "
                     f"{r['mae_w60_all']:.4f} | {r['median_abs_rel_EA_all']:.4f} | {r['median_abs_rel_EA_overlapping']:.4f} | {r['bias_EA_overlapping']:+.4f} | "
                     f"{fmt(r, 'price_mae_w60_all')} | {fmt(r, 'price_abs_rel_EA_all')} |")
    lines += ["", "On the Delta O = 0 control (no shared tower):", "",
              "| level | MAE_w | MAE_w60 | median abs rel E_A | median rel E_A (bias) | price MAE_w60 | price abs rel E_A |", "|---|---|---|---|---|---|---|"]
    for r in df.to_dict("records"):
        lines.append(f"| {r['level']} | {r['mae_w_control']:.4f} | {r['mae_w60_control']:.4f} | {r['median_abs_rel_EA_control']:.4f} | "
                     f"{r['bias_EA_control']:+.4f} | {fmt(r, 'price_mae_w60_control')} | {fmt(r, 'price_abs_rel_EA_control')} |")
    (out / "hwprice.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
