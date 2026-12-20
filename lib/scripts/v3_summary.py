"""Final v3 tables: per species, task and readout the accuracy on the test split and the loss against the 60 layers,
absolute and relative (metric / metric(60 layers) - 1, paired bootstrap 95 % interval over the same test events), with
the oracle eta of the readout, parameters and predictions/s (speed.json; see the note under the tables).

Segmentation: MAE_w60 (mean over the test pairs; also per overlap class; train.event_metrics on merged cells) and the
median |E_A estimate / E_A - 1| of the pairs that share a tower. Momentum: sigma68 = (q84 - q16) / 2 of p_hat / p - 1
(absolute loss in percentage points), also in 0-10 / 10-40 / 40-80 GeV/c; and the median absolute relative error
MdAPE = median |p_hat / p - 1| (over- and underestimates do not cancel; the median, because below 2 GeV/c a few percent of
the showers get p_hat > 2 p and dominate the mean), also in 0-5 / 5-20 / 20-50 / 50-80 GeV/c, with the mean (MAPE) and
the share of showers off by more than a factor 2 for reference. Angle: sigma68 of
theta_hat - theta in mrad. The readouts are compared on the same events (checked by event number or pair id).

The two 7-channel readouts are also compared with each other: metric(5/10/15) / metric(ePIC 7) - 1 per species and task,
with its paired bootstrap 95 % interval (seven_<split>).

    python lib/scripts/v3_summary.py [--split test] [--boot 1000] [--lang en|hu]
Output: lib/readout/results/v3/final_<split>[_hu].md, final_<split>.csv, seven_<split>[_hu].md and seven_<split>.csv
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

LIB = Path(__file__).resolve().parents[1]
RES = LIB / "readout" / "results" / "v3"
CK = LIB / "cache" / "v3"
ORDER = ("60", "hw1", "f7", "epic7")
LABEL = {"en": {"60": "60 layers", "hw1": "hw#1, 13 ch.: 3 2 2 2 2 3 3 3 8 8 8 8 8", "f7": "7 ch. of 5/10/15: 5 5 5 5 10 15 15",
                "epic7": "ePIC 7 ch.: 5 5 10 10 10 10 10"},
         "hu": {"60": "60 réteg", "hw1": "hw#1, 13 cs.: 3 2 2 2 2 3 3 3 8 8 8 8 8", "f7": "7 cs., 5/10/15: 5 5 5 5 10 15 15",
                "epic7": "ePIC 7 cs.: 5 5 10 10 10 10 10"}}
SPECIES = {"en": {"proton": "proton", "pion": "pion", "electron": "electron"}, "hu": {"proton": "proton", "pion": "pion", "electron": "elektron"}}
TXT = {
    "en": dict(seg="**Segmentation (test pairs of the 2M sets)**", energy="**Momentum (test showers)**", angle="**Polar angle θ (test showers)**",
               mape_h="**Momentum, median absolute relative error MdAPE = median |p̂/p − 1| (test showers)**", mape_c="MdAPE",
               mape_bins="MdAPE at 0–5 / 5–20 / 20–50 / 50–80 GeV/c", mape_mean="MAPE (mean)",
               f2="off by > 2× (p̂ > 2p or p̂ < p/2)",
               sp="species", ro="readout", eta="oracle η", loss_abs="loss vs 60 layers, absolute", loss_rel="loss vs 60 layers, relative [95 %]",
               mae="MAE_w60", by_cls="MAE_w60 by overlap class 0 / 10 / 20 / 30 / 40+", ea="median abs rel E_A, shared tower",
               s68e="σ68 of p̂/p − 1", med="median", bins="σ68 at 0–10 / 10–40 / 40–80 GeV/c", s68a="σ68 of θ̂ − θ (mrad)",
               par="parameters", rate="predictions/s",
               rate_note=('predictions/s: the v3 code (BF16, batches of 512 showers or 64 pairs) on the first showers '
                          'of the test split, which are smaller than average ([`speed.json`](speed.json), 2026-12-09). '
                          'Measured again on a random sample of the test split, also with the inference changes and '
                          '`torch.compile`: README, [Inference speed]'
                          '(../../README.md#inference-speed-what-limits-it-and-how-fast-it-gets).')),
    "hu": dict(seg="**Szegmentáció (a 2M-os pár-adathalmazok tesztpárjai)**", energy="**Impulzus (tesztzáporok)**", angle="**Polárszög θ (tesztzáporok)**",
               mape_h="**Impulzus, medián abszolút relatív hiba, MdAPE = medián |p̂/p − 1| (tesztzáporok)**", mape_c="MdAPE",
               mape_bins="MdAPE 0–5 / 5–20 / 20–50 / 50–80 GeV/c-nél", mape_mean="MAPE (átlag)",
               f2="több mint kétszeres hiba (p̂ > 2p vagy p̂ < p/2)",
               sp="részecske", ro="kiolvasás", eta="orákulum η", loss_abs="romlás a 60 réteghez, abszolút",
               loss_rel="romlás a 60 réteghez, relatív [95 %]", mae="MAE_w60", by_cls="MAE_w60 átfedési osztályonként 0 / 10 / 20 / 30 / 40+",
               ea="\\|E_A rel\\| mediánja, közös tornyú párok", s68e="p̂/p − 1 σ68-a", med="medián", bins="σ68 0–10 / 10–40 / 40–80 GeV/c-nél",
               s68a="θ̂ − θ σ68-a (mrad)", par="paraméter", rate="predikció/s",
               rate_note=('predikció/s: a v3 kód (bf16, 512 záporos vagy 64 páros batchek) a tesztminta első záporain, '
                          'amelyek az átlagnál kisebbek ([`speed.json`](speed.json), 2026-12-09). A tesztminta egy '
                          'véletlen részén újramérve, a kódváltoztatásokkal és `torch.compile`-lal is: README, '
                          '[A hálók sebessége]'
                          '(../../README.hu.md#a-hálók-sebessége-mi-korlátozza-és-meddig-gyorsítható).')),
}


def sigma68(x):
    q16, q84 = np.quantile(x, [0.16, 0.84])
    return (q84 - q16) / 2


def boot_rel(f, a, b, rng, n_boot):
    """f(b) / f(a) - 1 and its paired bootstrap 95 % interval over the same events."""
    n = len(a)
    d = [f(b[i]) / f(a[i]) - 1 for i in (rng.integers(n, size=n) for _ in range(n_boot))]
    lo, hi = np.percentile(d, [2.5, 97.5])
    return f(b) / f(a) - 1, lo, hi


def fmt_pct(x, lang):
    s = f"{100 * x:+.1f} %"
    return s.replace(".", ",") if lang == "hu" else s


def num(x, nd, lang):
    s = f"{x:.{nd}f}"
    return s.replace(".", ",") if lang == "hu" else s


SEVEN = {
    "en": dict(head="**The two 7-channel readouts: metric(5/10/15) / metric(ePIC 7) − 1 on the same {split} events, paired "
                    "bootstrap 95 % interval (negative: 5/10/15 is better)**",
               task="task", seg="segmentation MAE_w60", energy="momentum σ68", mape="momentum MdAPE", angle="polar angle σ68 (mrad)",
               rel="5/10/15 / ePIC 7 − 1 [95 %]"),
    "hu": dict(head="**A két 7 csatornás kiolvasás: metrika(5/10/15) / metrika(ePIC 7) − 1 ugyanazokon a {split} eseményeken, "
                    "páros bootstrap 95 %-os intervallum (negatív: az 5/10/15 a jobb)**",
               task="feladat", seg="szegmentáció MAE_w60", energy="impulzus σ68", mape="impulzus MdAPE", angle="polárszög σ68 (mrad)",
               rel="5/10/15 / ePIC 7 − 1 [95 %]"),
}


def seven(split, L, rng, n_boot):
    """5/10/15 against ePIC 7 on the same events: the ratio of the metrics and its paired bootstrap interval."""
    S = SEVEN[L]
    name = {"test": "teszt", "val": "validációs"}.get(split, split) if L == "hu" else split
    md = ["\n" + S["head"].format(split=name) + "\n",
          "| " + " | ".join([TXT[L]["sp"], S["task"], "5/10/15", "ePIC 7", S["rel"]]) + " |", "|---|---|---|---|---|"]
    rows = []
    for sp in SPECIES[L]:
        for task in ("seg", "energy", "mape", "angle"):
            ftask = "energy" if task == "mape" else task
            d7, de = (np.load(RES / sp / f"{ftask}_{ro}_{split}.npz") for ro in ("f7", "epic7"))
            ident = "pair" if task == "seg" else "event_number"
            if not np.array_equal(d7[ident], de[ident]):
                raise ValueError(f"{sp} {task}: 5/10/15 and ePIC 7 not on the same events in the same order")
            get = (lambda d: d["mae_layer"]) if task == "seg" else (lambda d: np.abs(d["err"])) if task == "mape" else (lambda d: d["err"])
            metric = np.mean if task == "seg" else np.median if task == "mape" else sigma68
            x7, xe = get(d7), get(de)
            r = boot_rel(metric, xe, x7, rng, n_boot)
            m7, me = metric(x7), metric(xe)
            val = (lambda m: num(m, 4, L)) if task == "seg" else (lambda m: num(m, 3, L)) if task == "angle" else (lambda m: num(100 * m, 2, L) + " %")
            md.append(f"| {SPECIES[L][sp]} | {S[task]} | {val(m7)} | {val(me)} | {fmt_pct(r[0], L)} [{fmt_pct(r[1], L)}, {fmt_pct(r[2], L)}] |")
            rows.append(dict(species=sp, task=task, f7=m7, epic7=me, rel=r[0], lo=r[1], hi=r[2], n=len(x7)))
    suffix = "" if L == "en" else "_hu"
    (RES / f"seven_{split}{suffix}.md").write_text("\n".join(md) + "\n")
    if L == "en":
        pd.DataFrame(rows).to_csv(RES / f"seven_{split}.csv", index=False, float_format="%.6g")
    return md


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="test")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--lang", choices=("en", "hu"), default="en")
    a = ap.parse_args()
    L, T = a.lang, dict(TXT[a.lang])
    if a.split != "test":   # the headings name the scored split
        for k in ("seg", "energy", "angle", "mape_h"):
            T[k] = T[k].replace("test pairs", f"{a.split} pairs").replace("test showers", f"{a.split} showers") \
                       .replace("tesztpárjai", "validációs párjai").replace("tesztzáporok", "validációs záporok")
    rng = np.random.default_rng(1)
    oracle = pd.read_csv(RES / "oracle_train.csv")
    speed = json.loads((RES / "speed.json").read_text()) if (RES / "speed.json").exists() else {}
    rows, md = [], []
    for task in ("seg", "energy", "mape", "angle"):
        md.append("\n" + T["mape_h" if task == "mape" else task] + "\n")
        if task == "mape":
            head = [T["sp"], T["ro"], T["mape_c"], T["loss_abs"], T["loss_rel"], T["mape_bins"], T["mape_mean"], T["f2"]]
        elif task == "seg":
            head = [T["sp"], T["ro"], T["eta"], T["mae"], T["loss_abs"], T["loss_rel"], T["by_cls"], T["ea"], T["par"], T["rate"]]
        elif task == "energy":
            head = [T["sp"], T["ro"], T["eta"], T["s68e"], T["loss_abs"], T["loss_rel"], T["med"], T["bins"], T["par"], T["rate"]]
        else:
            head = [T["sp"], T["ro"], T["eta"], T["s68a"], T["loss_abs"], T["loss_rel"], T["med"], T["par"], T["rate"]]
        md.append("| " + " | ".join(head) + " |")
        md.append("|" + "---|" * len(head))
        for sp in SPECIES[L]:
            base = None
            for ro in ORDER:
                ftask = "energy" if task == "mape" else task
                f = RES / sp / f"{ftask}_{ro}_{a.split}.npz"
                if not f.exists():
                    continue
                d = np.load(f)
                ident = d["pair"] if task == "seg" else d["event_number"]
                meta = json.loads((CK / sp / f"{ftask}_{ro}.json").read_text())
                o = oracle[(oracle.species == sp) & (oracle.readout == ro) & (oracle.overlap.astype(str) == "all")]
                eta = num(float(o.eta.iloc[0]), 3, L) if len(o) else "–"
                r = speed.get(f"{sp}|{ftask}|{ro}")
                rate = f"{r:,.0f}".replace(",", " ") if r else "–"
                par = num(meta["parameters"] / 1e6, 2, L) + " M"
                x = d["mae_layer"] if task == "seg" else np.abs(d["err"]) if task == "mape" else d["err"]
                metric = np.mean if task == "seg" else np.median if task == "mape" else sigma68
                m = metric(x)
                if ro == "60":
                    base, base_ident = x, ident
                    rel = absd = None
                elif base is not None:
                    if not np.array_equal(base_ident, ident):
                        raise ValueError(f"{sp} {task} {ro}: not the same events in the same order as the 60 layers")
                    rel = boot_rel(metric, base, x, rng, a.boot)
                    absd = m - metric(base)
                rel_s = "–" if rel is None else f"{fmt_pct(rel[0], L)} [{fmt_pct(rel[1], L)}, {fmt_pct(rel[2], L)}]"
                if task == "mape":
                    abs_s = "–" if absd is None else ("+" if absd >= 0 else "") + num(100 * absd, 2, L) + " pp"
                    p = d["momentum"]
                    bins = " / ".join(num(100 * np.median(x[(p >= lo) & (p < hi)]), 1, L) + " %" for lo, hi in ((0, 5), (5, 20), (20, 50), (50, 80.01)))
                    f2 = np.mean(np.abs(np.log1p(d["err"])) > np.log(2))
                    md.append(f"| {SPECIES[L][sp]} | {LABEL[L][ro]} | {num(100 * m, 2, L)} % | {abs_s} | {rel_s} | {bins} | "
                              f"{num(100 * x.mean(), 2, L)} % | {num(100 * f2, 2, L)} % |")
                elif task == "seg":
                    abs_s = "–" if absd is None else ("+" if absd >= 0 else "") + num(absd, 4, L)
                    by_cls = " / ".join(num(x[d["overlap"] == c].mean(), 4, L) for c in (0, 10, 20, 30, 40))
                    ea = np.median(np.abs(d["ea_rel"][d["shared_tower"]]))
                    md.append(f"| {SPECIES[L][sp]} | {LABEL[L][ro]} | {eta} | {num(m, 4, L)} | {abs_s} | {rel_s} | {by_cls} | {num(100 * ea, 1, L)} % | {par} | {rate} |")
                elif task == "energy":
                    abs_s = "–" if absd is None else ("+" if absd >= 0 else "") + num(100 * absd, 2, L) + " pp"
                    p = d["momentum"]
                    bins = " / ".join(num(100 * sigma68(x[(p >= lo) & (p < hi)]), 2, L) + " %" for lo, hi in ((0, 10), (10, 40), (40, 80.01)))
                    med = ("+" if np.median(x) >= 0 else "") + num(100 * np.median(x), 2, L) + " %"
                    md.append(f"| {SPECIES[L][sp]} | {LABEL[L][ro]} | {eta} | {num(100 * m, 2, L)} % | {abs_s} | {rel_s} | {med} | {bins} | {par} | {rate} |")
                else:
                    abs_s = "–" if absd is None else ("+" if absd >= 0 else "") + num(absd, 3, L) + " mrad"
                    med = ("+" if np.median(x) >= 0 else "") + num(np.median(x), 3, L)
                    md.append(f"| {SPECIES[L][sp]} | {LABEL[L][ro]} | {eta} | {num(m, 3, L)} | {abs_s} | {rel_s} | {med} | {par} | {rate} |")
                rows.append(dict(task=task, species=sp, readout=ro, metric=m, loss_abs=absd, loss_rel=None if rel is None else rel[0],
                                 lo=None if rel is None else rel[1], hi=None if rel is None else rel[2],
                                 median=None if task in ("seg", "mape") else float(np.median(x)), n=len(x)))
    md.append("\n" + T["rate_note"])
    suffix = "" if L == "en" else "_hu"
    (RES / f"final_{a.split}{suffix}.md").write_text("\n".join(md) + "\n")
    if L == "en":
        pd.DataFrame(rows).to_csv(RES / f"final_{a.split}.csv", index=False, float_format="%.6g")
    md += seven(a.split, L, rng, a.boot)
    print("\n".join(md))


if __name__ == "__main__":
    main()
