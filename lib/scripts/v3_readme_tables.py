"""The compact tables of the v3 README (English and Hungarian), built from the final csv files, so that no number is
copied by hand.

    python lib/scripts/v3_readme_tables.py [--split test] [--lang en|hu] [--fill TEMPLATE OUT]
Output: printed markdown tables; with --fill the markers {{MAIN}} {{GAIN}} {{SEG}} {{ABLATION}} {{EDGE}} {{LOWP}}
{{SEGCLASSES}} {{DASHBOARD}} {{SYMBOLIC}} of TEMPLATE are replaced and the result written to OUT.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3_train as v  # noqa: E402

RO = ("60", "hw1", "f7", "epic7")
SP = ("proton", "pion", "electron")
LAB = {"en": {"60": "60 layers", "hw1": "hw#1 (13)", "f7": "5/10/15 (7)", "epic7": "ePIC 7"},
       "hu": {"60": "60 réteg", "hw1": "hw#1 (13)", "f7": "5/10/15 (7)", "epic7": "ePIC 7"}}
SPN = {"en": {s: s for s in SP}, "hu": {"proton": "proton", "pion": "pion", "electron": "elektron"}}


def fmt(x, nd, lang, pct=False, sign=False):
    s = f"{100 * x:+.{nd}f}" if (pct and sign) else f"{100 * x:.{nd}f}" if pct else f"{x:.{nd}f}"
    s = (s.replace(".", ",") if lang == "hu" else s).replace("-", "−")     # the minus sign of the prose
    return s + (" %" if pct else "")


def thou(n, lang):
    return f"{n:,}".replace(",", " ") if lang == "hu" else f"{n:,}"


def num(x, lang):
    """0, 0.5, 1, 2, 5 without trailing zeros, with a decimal comma in Hungarian."""
    s = f"{x:g}"
    return s.replace(".", ",") if lang == "hu" else s


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="test")
    ap.add_argument("--lang", choices=("en", "hu"), default="en")
    ap.add_argument("--fill", nargs=2, metavar=("TEMPLATE", "OUT"))
    a = ap.parse_args()
    tables = {}
    L = a.lang
    R = v.RES
    f = pd.read_csv(R / f"final_{a.split}.csv")
    o = pd.read_csv(R / "oracle_train.csv")
    o = o[o.overlap.astype(str) == "all"]
    hd = {"en": ["species", "readout", "oracle η", "segmentation MAE_w60", "momentum σ68", "polar angle σ68"],
          "hu": ["részecske", "kiolvasás", "orákulum η", "szegmentáció MAE_w60", "impulzus σ68", "polárszög σ68"]}[L]
    out = ["| " + " | ".join(hd) + " |", "|" + "---|" * len(hd)]
    for sp in SP:
        for ro in RO:
            cells = []
            for task, nd, pct, unit in (("seg", 4, False, ""), ("energy", 2, True, ""), ("angle", 3, False, " mrad")):
                r = f[(f.task == task) & (f.species == sp) & (f.readout == ro)].iloc[0]
                val = fmt(r.metric, nd, L, pct=pct) + unit
                cells.append(val if ro == "60" else f"{val} ({fmt(r.loss_rel, 1, L, pct=True, sign=True)})")
            eta = o[(o.species == sp) & (o.readout == ro)].eta
            out.append(f"| {SPN[L][sp]} | {LAB[L][ro]} | {'0' if ro == '60' else fmt(float(eta.iloc[0]), 3, L)} | " + " | ".join(cells) + " |")
    g = f[f.task.isin(["seg", "energy", "angle"])]                  # the tasks of the table
    hw = max((g.hi - g.lo).max() / 2, 0)
    out.append("")
    out.append({"en": f"Largest half-width of the losses' 95 % intervals: ±{100 * hw:.1f} percentage points.",
                "hu": f"A romlások 95 %-os intervallumainak legnagyobb félszélessége: ±{fmt(hw, 1, L, pct=True).replace(' %', '')} százalékpont."}[L])
    tables["MAIN"] = "\n".join(out)
    # network gain
    g = pd.read_csv(R / "reliability" / f"reference_{a.split}.csv")
    hd = {"en": ["species", "readout", "sum", "trees", "network", "gain over the sum", "gain over the trees", "readout loss: trees",
                 "readout loss: network"],
          "hu": ["részecske", "kiolvasás", "összeg", "fa", "háló", "nyereség az összeghez", "nyereség a fához", "kiolvasás romlása: fa",
                 "kiolvasás romlása: háló"]}[L]
    out = ["| " + " | ".join(hd) + " |", "|" + "---|" * len(hd)]
    for sp in SP:
        for ro in ("60", "hw1", "epic7", "f7"):
            r = g[(g.species == sp) & (g.readout == ro)].iloc[0]
            lt = "–" if ro == "60" else fmt(r.loss_gbdt, 1, L, pct=True, sign=True)
            ln = "–" if ro == "60" else fmt(r.loss_network, 1, L, pct=True, sign=True)
            out.append(f"| {SPN[L][sp]} | {LAB[L][ro]} | {fmt(r.sigma68_sum, 2, L, pct=True)} | {fmt(r.sigma68_gbdt, 2, L, pct=True)} | "
                       f"{fmt(r.sigma68_network, 2, L, pct=True)} | {fmt(r.gain_over_sum, 1, L, pct=True)} | {fmt(r.gain_over_gbdt, 1, L, pct=True)} | {lt} | {ln} |")
    tables["GAIN"] = "\n".join(out)
    # segmentation by readout: floor, energies
    u = pd.read_csv(R / f"seg_usability_{a.split}.csv")
    hd = {"en": ["species", "readout", "MAE_w60", "floor of the readout", "network above the floor", "median |Ê/E − 1|, smaller shower",
                 "both energies within 10 %", "within 10 %, showers sharing a tower"],
          "hu": ["részecske", "kiolvasás", "MAE_w60", "a kiolvasás alsó korlátja", "a háló a korlát fölött", "medián |Ê/E − 1|, kisebb zápor",
                 "mindkét energia 10 %-on belül", "10 %-on belül, közös tornyú párok"]}[L]
    out = ["| " + " | ".join(hd).replace("|Ê", "\\|Ê").replace("1|,", "1\\|,") + " |", "|" + "---|" * len(hd)]
    for sp in SP:
        for ro in RO:
            ra = u[(u.species == sp) & (u.readout == ro) & (u.pairs == "all pairs")].iloc[0]
            rs = u[(u.species == sp) & (u.readout == ro) & (u.pairs == "showers sharing a tower")].iloc[0]
            out.append(f"| {SPN[L][sp]} | {LAB[L][ro]} | {fmt(ra.mae, 4, L)} | {fmt(ra.floor, 4, L)} | {fmt(ra.mae - ra.floor, 4, L)} | "
                       f"{fmt(ra.med_small, 1, L, pct=True)} | {fmt(ra.within10, 1, L, pct=True)} | {fmt(rs.within10, 1, L, pct=True)} |")
    tables["SEG"] = "\n".join(out)
    # ablation
    b = pd.read_csv(R / "back" / f"ablation_{a.split}.csv")
    labb = {"en": {"60": "60 layers, seed 0", "60_seed1": "60 layers, seed 1 (training noise)", "hw1": "hw#1: 3 2 2 2 2 3 3 3 \\| 8 8 8 8 8",
                   "f20hw": "fine front 20 × 1 \\| hw#1 back 8 8 8 8 8", "hwf40": "hw#1 front 3 2 2 2 2 3 3 3 \\| fine back 40 × 1",
                   "f40": "layers 0–39 only, the back dropped"},
            "hu": {"60": "60 réteg, seed 0", "60_seed1": "60 réteg, seed 1 (tanítási zaj)", "hw1": "hw#1: 3 2 2 2 2 3 3 3 \\| 8 8 8 8 8",
                   "f20hw": "finom első 20 × 1 \\| hw#1 hátulja 8 8 8 8 8", "hwf40": "hw#1 eleje 3 2 2 2 2 3 3 3 \\| finom hátsó 40 × 1",
                   "f40": "csak a 0–39. réteg, a hátulja elhagyva"}}[L]
    hd = {"en": ["readout", "channels", "σ68", "loss against 60 layers [95 %]"], "hu": ["kiolvasás", "csatorna", "σ68", "romlás a 60 réteghez [95 %]"]}[L]
    out = ["| " + " | ".join(hd) + " |", "|" + "---|" * len(hd)]
    for _, r in b.iterrows():
        sep = "; " if L == "hu" else ", "                     # Hungarian decimals use the comma
        loss = "–" if r.readout == "60" else (f"{fmt(r.loss, 1, L, pct=True, sign=True)} [{fmt(r.lo, 1, L, pct=True, sign=True).replace(' %', '')}"
                                              f"{sep}{fmt(r.hi, 1, L, pct=True, sign=True).replace(' %', '')}]")
        out.append(f"| {labb[r.readout]} | {int(r.channels)} | {fmt(r.sigma68, 2, L, pct=True)} | {loss} |")
    tables["ABLATION"] = "\n".join(out)
    # the edge of the detector
    e = pd.read_csv(R / "reliability" / f"edge_losses_{a.split}.csv")
    hd = {"en": ["species", "showers", "share", "σ68, 60 layers", "off by > 2×", "loss: hw#1", "loss: ePIC 7", "loss: 5/10/15"],
          "hu": ["részecske", "záporok", "arány", "σ68, 60 réteg", "több mint 2× hiba", "romlás: hw#1", "romlás: ePIC 7", "romlás: 5/10/15"]}[L]
    grp = {"en": {"contained": "energy ≥ 5 towers from the edge", "edge": "energy < 5 towers from the edge"},
           "hu": {"contained": "energia ≥ 5 toronyra a széltől", "edge": "energia < 5 toronyra a széltől"}}[L]
    out = ["| " + " | ".join(hd) + " |", "|" + "---|" * len(hd)]
    for sp in SP:
        for gname in ("contained", "edge"):
            q = e[(e.species == sp) & (e.group == gname)].set_index("readout")
            out.append(f"| {SPN[L][sp]} | {grp[gname]} | {fmt(q.loc['60', 'share'], 1, L, pct=True)} | {fmt(q.loc['60', 'sigma68'], 2, L, pct=True)} | "
                       f"{fmt(q.loc['60', 'off_by_2'], 2, L, pct=True)} | " + " | ".join(fmt(q.loc[r, 'loss'], 1, L, pct=True, sign=True)
                                                                              for r in ("hw1", "epic7", "f7")) + " |")
    tables["EDGE"] = "\n".join(out)
    # below 5 GeV/c
    lp = pd.read_csv(R / "reliability" / f"lowp_{a.split}.csv")
    hd = {"en": ["species", "p (GeV/c)", "showers", "median p̂/p", "σ68", "off by > 2×", "median \\|p̂ − p\\| (GeV/c)", "σ68 of the trees"],
          "hu": ["részecske", "p (GeV/c)", "záporok", "medián p̂/p", "σ68", "több mint 2× hiba", "medián \\|p̂ − p\\| (GeV/c)", "a fa σ68-a"]}[L]
    out = ["| " + " | ".join(hd) + " |", "|" + "---|" * len(hd)]
    for _, r in lp.iterrows():
        rng_ = f"{num(r.p_lo, L)}–{num(r.p_hi, L)}"
        out.append(f"| {SPN[L][r.species]} | {rng_} | {thou(int(r.showers), L)} | {fmt(r.response, 3, L)} | {fmt(r.sigma68, 1, L, pct=True)} | "
                   f"{fmt(r.off_by_2, 1, L, pct=True)} | {fmt(r.mdae_gev, 3, L)} | {fmt(r.sigma68_gbdt, 1, L, pct=True)} |")
    tables["LOWP"] = "\n".join(out)
    # segmentation by overlap class (protons)
    c = pd.read_csv(R / f"seg_classes_{a.split}.csv")
    c = c[c.species == "proton"].set_index("overlap")
    head = {"en": "proton test pairs", "hu": "proton tesztpárok"}[L]
    rows_ = {"en": [("both showers ≥ 5 towers from the edge", lambda r: fmt(r.contained, 1, L, pct=True)),
                    ("MAE_w60, 60 layers", lambda r: fmt(r.mae, 4, L)), ("MAE_w60 of p = 0.5 in every cell", lambda r: fmt(r.mae_half, 4, L)),
                    ("ratio", lambda r: fmt(r.mae / r.mae_half, 3, L)), ("decisiveness ⟨\\|2p − 1\\|⟩", lambda r: fmt(r.decisiveness, 3, L))],
             "hu": [("mindkét zápor ≥ 5 toronyra a széltől", lambda r: fmt(r.contained, 1, L, pct=True)),
                    ("MAE_w60, 60 réteg", lambda r: fmt(r.mae, 4, L)), ("MAE_w60, ha minden cellában p = 0,5", lambda r: fmt(r.mae_half, 4, L)),
                    ("arány", lambda r: fmt(r.mae / r.mae_half, 3, L)), ("döntöttség ⟨\\|2p − 1\\|⟩", lambda r: fmt(r.decisiveness, 3, L))]}[L]
    out = [f"| {head} | 0 % | 10 % | 20 % | 30 % | 40+ % |", "|---|---|---|---|---|---|"]
    for name, f_ in rows_:
        out.append(f"| {name} | " + " | ".join(f_(c.loc[k]) for k in (0, 10, 20, 30, 40)) + " |")
    tables["SEGCLASSES"] = "\n".join(out)
    # dashboard tables (the manifests of v3_dashboard.py)
    hd = {"en": ["species", "readout", "pairs", "rows", "parts", "size", "bytes per row"],
          "hu": ["részecske", "kiolvasás", "párok", "sorok", "részfájlok", "méret", "bájt/sor"]}[L]
    out = ["| " + " | ".join(hd) + " |", "|" + "---|" * len(hd)]
    tot_rows = tot_bytes = 0
    for sp in SP:
        for ro in ("60", "hw1", "epic7"):
            m = json.loads((v.LIB / "cache" / "dashboard_v3" / f"v3_{sp}_{ro}" / "_manifest.json").read_text())
            size = sum(q["bytes"] for q in m["parts"])
            tot_rows, tot_bytes = tot_rows + m["rows"], tot_bytes + size
            out.append(f"| {SPN[L][sp]} | {LAB[L][ro]} | {thou(m['events'], L)} | {thou(m['rows'], L)} | {len(m['parts'])} | "
                       f"{fmt(size / 1e9, 1, L)} GB | {fmt(size / m['rows'], 1, L)} |")
    out.append(f"| {dict(en='total', hu='összesen')[L]} | | | {thou(tot_rows, L)} | | {fmt(tot_bytes / 1e9, 1, L)} GB | "
               f"{fmt(tot_bytes / tot_rows, 1, L)} |")
    tables["DASHBOARD"] = "\n".join(out)
    # the formulas of the hw#1 networks' corrections (v3_symbolic.py --mode summary)
    sym = (R / f"symbolic_hw1{'' if L == 'en' else '_hu'}.md").read_text().splitlines()
    first = next(i for i, line in enumerate(sym) if line.startswith("|"))
    tables["SYMBOLIC"] = "\n".join(sym[first:]).rstrip()          # the table and the list of formulas, without the heading
    if a.fill:
        text = Path(a.fill[0]).read_text()
        for k, t in tables.items():
            text = text.replace("{{" + k + "}}", t)
        if "{{" in text:
            raise ValueError("a marker was not filled")
        Path(a.fill[1]).write_text(text)
        print(f"written {a.fill[1]}")
    else:
        print("\n\n".join(tables.values()))


if __name__ == "__main__":
    main()
