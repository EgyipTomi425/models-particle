"""Independent checks of the v3 outputs: every number in the final tables recomputed by a second code path, structural
checks of all per-event results, reproducibility of the Shap-CAM reruns, and checksums of the checkpoints.

    python lib/scripts/v3_verify.py [--splits val test] [--orig DIR]   (DIR: Shap-CAM outputs before the reruns)
Output: lib/readout/results/v3/checks_<splits>.txt, one line per check (PASS / FAIL / SKIP and the largest deviation);
lib/readout/results/v3/checkpoints.sha256
"""

import argparse
import glob
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3_train as v  # noqa: E402

RES = v.RES
SPECIES = ("proton", "pion", "electron")
RO = ("60", "hw1", "epic7", "f7")
lines = []


def check(name, ok, detail=""):
    lines.append(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def skip(name, why):
    lines.append(f"SKIP  {name}  ({why})")


def s68_pandas(x):
    s = pd.Series(x)
    return (s.quantile(0.84) - s.quantile(0.16)) / 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--orig", default=None, help="directory with the Shap-CAM outputs before the reruns")
    a = ap.parse_args()
    data = {}
    for sp in SPECIES:
        d = v.DATA / sp
        data[sp] = dict(event=np.load(d / "event_number.npy"), split=np.load(d / "split.npy"), momentum=np.load(d / "momentum.npy"),
                        theta=np.load(d / "theta.npy"))
        tab = pq.read_table(v.PAIRS / f"pairs_{v.PAIR_SET[sp]}" / "part-00000.parquet", columns=["pair", "split"]).to_pandas()
        data[sp]["pairs"] = tab
    # 1-2. per-event results: present, the split's events in order, finite, err reproducible, same events across readouts
    for split in a.splits:
        for sp in SPECIES:
            dd = data[sp]
            ids = np.flatnonzero(dd["split"] == v.SPLITS[split])
            pair_ids = dd["pairs"].pair.to_numpy()[dd["pairs"].split.to_numpy() == split]
            for task in ("energy", "angle", "seg"):
                for ro in RO:
                    f = RES / sp / f"{task}_{ro}_{split}.npz"
                    name = f"{split} {sp} {task} {ro}"
                    if not f.exists():
                        skip(f"results {name}", "missing")
                        continue
                    z = np.load(f)
                    if task == "seg":
                        ok = np.array_equal(z["pair"], pair_ids)
                        fin = all(np.isfinite(z[k]).all() for k in ("mae_layer", "mae_channel"))
                        check(f"results {name}: the split's {len(pair_ids):,} pairs in order, finite", ok and fin)
                        continue
                    ok = np.array_equal(z["event_number"], dd["event"][ids])
                    truth = dd["momentum"][ids] if task == "energy" else dd["theta"][ids]
                    err = np.exp(z["out"]) / truth - 1 if task == "energy" else (z["out"] - truth) * 1e3
                    dev = np.abs(err - z["err"]).max()
                    check(f"results {name}: the split's {len(ids):,} showers in order, finite, err from out", ok and np.isfinite(z["out"]).all()
                          and dev < 1e-9, f"max |err - recomputed| {dev:.1e}")
    # 3. the final tables recomputed with pandas
    for split in a.splits:
        f = RES / f"final_{split}.csv"
        if not f.exists():
            skip(f"final_{split}.csv", "missing")
            continue
        t = pd.read_csv(f)
        worst = 0.0
        for _, r in t.iterrows():
            ftask = "energy" if r.task == "mape" else r.task
            z = np.load(RES / r.species / f"{ftask}_{r.readout}_{split}.npz")
            if r.task == "seg":
                m = pd.Series(z["mae_layer"]).mean()
            elif r.task == "mape":
                m = pd.Series(np.abs(z["err"])).median()
            else:
                m = s68_pandas(z["err"])
            worst = max(worst, abs(m - r.metric) / abs(m))
        check(f"final_{split}.csv: every metric recomputed with pandas", worst < 1e-5, f"largest relative deviation {worst:.1e} (csv has 6 digits)")
        for (task, sp), g in t.groupby(["task", "species"]):
            base = g[g.readout == "60"]
            if len(base) == 0:
                continue
            dev = max(abs(r.metric / base.metric.iloc[0] - 1 - r.loss_rel) for _, r in g.iterrows() if r.readout != "60") if len(g) > 1 else 0
            check(f"final_{split}.csv {task} {sp}: loss = metric / metric(60) - 1", dev < 1e-4, f"max deviation {dev:.1e}")
    # 3b. the two 7-channel readouts compared (v3_summary.py seven) and the bf16 / fp32 table (v3_precision.py)
    for split in a.splits:
        f = RES / f"seven_{split}.csv"
        if not f.exists():
            skip(f"seven_{split}.csv", "missing")
            continue
        t = pd.read_csv(f)
        worst, outside = 0.0, 0
        for _, r in t.iterrows():
            ftask = "energy" if r.task == "mape" else r.task
            z7, ze = (np.load(RES / r.species / f"{ftask}_{ro}_{split}.npz") for ro in ("f7", "epic7"))
            if r.task == "seg":
                m7, me = pd.Series(z7["mae_layer"]).mean(), pd.Series(ze["mae_layer"]).mean()
            elif r.task == "mape":
                m7, me = pd.Series(np.abs(z7["err"])).median(), pd.Series(np.abs(ze["err"])).median()
            else:
                m7, me = s68_pandas(z7["err"]), s68_pandas(ze["err"])
            worst = max(worst, abs(m7 / me - 1 - r.rel), abs(m7 - r.f7) / abs(m7), abs(me - r.epic7) / abs(me))
            outside += not (r.lo <= r.rel <= r.hi)
        check(f"seven_{split}.csv: 5/10/15 / ePIC 7 - 1 recomputed with pandas, inside its interval", worst < 1e-4 and outside == 0,
              f"largest deviation {worst:.1e}, {outside} estimates outside their interval")
    f = RES / "precision_test.csv"
    if "test" in a.splits and f.exists():
        t = pd.read_csv(f)
        fin = pd.read_csv(RES / "final_test.csv")
        dev = 0.0
        for _, r in t.iterrows():
            m = fin[(fin.task == r.task) & (fin.species == r.species) & (fin.readout == r.readout)].metric.iloc[0]
            base = t[(t.task == r.task) & (t.species == r.species) & (t.readout == "60")].iloc[0]
            dev = max(dev, abs(r.sigma68_fp32 - m) / m, abs(r.sigma68_bf16 / r.sigma68_fp32 - 1 - r.change),
                      abs(r.sigma68_fp32 / base.sigma68_fp32 - 1 - r.loss_fp32), abs(r.sigma68_bf16 / base.sigma68_bf16 - 1 - r.loss_bf16))
        check("precision_test.csv: the fp32 sigma68 are the final scoring's, changes and losses consistent", dev < 1e-4,
              f"largest deviation {dev:.1e}")
    # 4. per-GeV csv recomputed with a groupby
    for split in a.splits:
        f = RES / f"bins_energy_{split}.csv"
        if not f.exists():
            skip(f"bins_energy_{split}.csv", "missing")
            continue
        c = pd.read_csv(f)
        worst = 0.0
        for sp in SPECIES:
            z60 = np.load(RES / sp / f"energy_60_{split}.npz")
            for ro in RO:
                z = np.load(RES / sp / f"energy_{ro}_{split}.npz")
                df = pd.DataFrame(dict(b=z["bin"].astype(int), ae=np.abs(z["err"]), ae60=np.abs(z60["err"])))
                for w in (1, 5):
                    g = df.groupby(df.b // w)
                    mine = c[(c.species == sp) & (c.readout == ro) & (c.width == w)].set_index("p_lo")
                    mine.index = mine.index // w
                    worst = max(worst, (np.abs(mine.mdape - g.ae.median()) / g.ae.median()).max())
                    if ro != "60":
                        worst = max(worst, np.abs(mine.loss_rel - (g.ae.median() / g.ae60.median() - 1)).max())
        check(f"bins_energy_{split}.csv: MdAPE and loss per bin recomputed with a groupby", worst < 1e-4, f"largest deviation {worst:.1e}")
    # 5. reliability: sigma68 of the references and the network recomputed
    for split in a.splits:
        f = RES / "reliability" / f"reference_{split}.csv"
        if not f.exists():
            skip(f"reference_{split}.csv", "missing")
            continue
        c = pd.read_csv(f)
        worst = 0.0
        for _, r in c.iterrows():
            n = s68_pandas(np.load(RES / r.species / f"energy_{r.readout}_{split}.npz")["err"])
            g = s68_pandas(np.load(RES / "classic" / r.species / f"energy_gbdt_{r.readout}_{split}.npz")["err"])
            e = s68_pandas(np.load(RES / "classic" / r.species / f"energy_evis_{split}.npz")["err"])
            worst = max(worst, abs(n - r.sigma68_network) / n, abs(g - r.sigma68_gbdt) / g, abs(e - r.sigma68_sum) / e,
                        abs((1 - n / g) - r.gain_over_gbdt), abs((1 - n / e) - r.gain_over_sum))
        check(f"reference_{split}.csv: sigma68 and gains recomputed", worst < 1e-5, f"largest deviation {worst:.1e}")
    # 6. Shap-CAM profiles
    for f in sorted(glob.glob(str(RES / "shapcam" / "*.npz"))):
        z = np.load(f)
        name = Path(f).stem
        ok = abs(z["abs"].sum() - 1) < 1e-9 and abs(z["energy"].sum() - 1) < 1e-9 and (z["pos"] >= -1e-12).all() and (z["neg"] <= 1e-12).all()
        dev = np.abs(z["pos"] - z["neg"] - z["abs"]).max()
        check(f"shapcam {name}: shares sum to 1, pos >= 0 >= neg, pos + |neg| = abs per layer", ok and dev < 1e-9, f"max deviation {dev:.1e}")
        if "abs_by_momentum" in z.files:
            nb = z["bin_events"]
            rec = max(np.abs((z[f"{k}_by_momentum"] * nb[:, None]).sum(0) / nb.sum() - z[k]).max() for k in ("abs", "pos", "neg", "energy"))
            check(f"shapcam {name}: momentum bins recombine to the overall profile ({int(nb.sum()):,} events)", rec < 1e-9, f"max deviation {rec:.1e}")
        if a.orig and (Path(a.orig) / Path(f).name).exists() and "abs_by_momentum" not in z.files:
            skip(f"shapcam {name}: rerun", "not rerun yet")
        elif a.orig and (Path(a.orig) / Path(f).name).exists():
            o = np.load(Path(a.orig) / Path(f).name)
            dev = max(np.abs(o[k] - z[k]).max() for k in ("abs", "pos", "neg", "energy"))
            check(f"shapcam {name}: the rerun reproduces the original profile", dev < 1e-5 and int(o["events"]) == int(z["events"]),
                  f"max deviation {dev:.1e}, events {int(o['events']):,} / {int(z['events']):,}")
    # 7. test against val: the same ranking and similar size
    for task in ("energy", "angle", "seg"):
        for sp in SPECIES:
            got = {}
            for split in ("val", "test"):
                vals = {}
                for ro in RO:
                    f = RES / sp / f"{task}_{ro}_{split}.npz"
                    if f.exists():
                        z = np.load(f)
                        vals[ro] = z["mae_layer"].mean() if task == "seg" else s68_pandas(z["err"])
                got[split] = vals
            if len(got["val"]) == 4 and len(got["test"]) == 4:
                rank_v = sorted(RO, key=lambda r: got["val"][r])
                rank_t = sorted(RO, key=lambda r: got["test"][r])
                ratio = max(abs(got["test"][r] / got["val"][r] - 1) for r in RO)
                check(f"test vs val {task} {sp}: same readout ranking, metrics within 5 %", rank_v == rank_t and ratio < 0.05,
                      f"val {' < '.join(rank_v)}; test {' < '.join(rank_t)}; largest |test/val - 1| {100 * ratio:.1f} %")
            else:
                skip(f"test vs val {task} {sp}", "results missing")
    # 8. checksums of the checkpoints
    sums = []
    for sp in SPECIES:
        for f in sorted((v.CK / sp).glob("*.pt")):
            if f.stem.endswith("_check"):
                continue
            sums.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {sp}/{f.name}")
    (RES / "checkpoints.sha256").write_text("\n".join(sums) + "\n")
    check(f"checksums of {len(sums)} checkpoints written to checkpoints.sha256", len(sums) > 0)
    out = RES / f"checks_{'_'.join(a.splits)}.txt"
    out.write_text("\n".join(lines) + "\n")
    n_fail = sum(x.startswith("FAIL") for x in lines)
    print("\n".join(lines))
    print(f"\n{len(lines)} checks, {n_fail} FAIL -> {out}")


if __name__ == "__main__":
    main()
