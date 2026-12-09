"""How usable is the segmentation with each readout? The energies of the two showers after the split (test pairs).

Per pair, from the per-event results of v3_train.py (A/B oriented as in the metrics) and the visible energies of the two
showers: Ê_A/E_A - 1 (ea_rel) and Ê_B/E_B - 1 = -(Ê_A - E_A)/E_B (the shares of a cell sum to 1, so Ê_B = E_tot - Ê_A).
The smaller and the larger shower are told apart by the true visible energy.

Per species and readout, for all test pairs and for the pairs whose showers share a tower (elsewhere every tower
belongs to one shower):
- MAE_w60, the readout's floor (the MAE_w60 of its best answer: the true share of every channel) and the excess of the
  network over the floor;
- the median |Ê/E - 1| of the smaller and of the larger shower;
- the share of pairs with both energies within 5 / 10 / 20 %.
Per overlap class: the share of pairs with both energies within 10 % (also as a figure).

    python lib/scripts/v3_seg_usability.py [--split test]
Output: lib/readout/results/v3/seg_usability_<split>.md / .csv, seg_usability_classes_<split>.csv (per overlap class) and figures/seg_usability_<split>.png
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3_train as v  # noqa: E402

RO = [("60", "60 layers", "#2a78d6"), ("hw1", "hw#1 (13)", "#eb6834"), ("epic7", "ePIC 7", "#1baf7a"), ("f7", "5/10/15 (7)", "#6250d6")]
SPECIES = ("proton", "pion", "electron")
CLASSES = (0, 10, 20, 30, 40)
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#ecebe6", "#fcfcfb"


def visible_energy(sp):
    d = v.DATA / sp
    ptr = np.load(d / "ptr.npy")
    return np.add.reduceat(np.load(d / "e.npy", mmap_mode="r"), ptr[:-1], dtype=np.float64)


def style(ax, title):
    ax.set_facecolor(SURF)
    for s in ax.spines.values():
        s.set_color("#c3c2b7")
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_title(title, fontsize=9, color=INK, loc="left")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    rows, crows = [], []
    md = [f"\n**Segmentation: the energies of the two showers after the split ({a.split} pairs)**\n",
          "| species | pairs | readout | MAE_w60 | floor of the readout | network above the floor | median \\|Ê/E − 1\\|, smaller / larger shower "
          "| both within 5 / 10 / 20 % |", "|---|---|---|---|---|---|---|---|"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), sharex=True, layout="constrained")
    for j, sp in enumerate(SPECIES):
        tab = pq.read_table(v.PAIRS / f"pairs_{v.PAIR_SET[sp]}" / "part-00000.parquet").to_pandas()
        t = tab[tab.split == a.split]
        ev = np.load(v.DATA / sp / "event_number.npy")
        evis = visible_energy(sp)
        e_a = evis[np.searchsorted(ev, t.event_a.to_numpy())]
        e_b = evis[np.searchsorted(ev, t.event_b.to_numpy())]
        cls = t.overlap.to_numpy()
        for ro, lab, col in RO:
            z = np.load(v.RES / sp / f"seg_{ro}_{a.split}.npz")
            if not np.array_equal(z["pair"], t.pair.to_numpy()):
                raise ValueError(f"{sp} {ro}: not the {a.split} pairs in order")
            ra = z["ea_rel"]
            rb = -ra * e_a / e_b
            small = np.where(e_a <= e_b, np.abs(ra), np.abs(rb))
            large = np.where(e_a <= e_b, np.abs(rb), np.abs(ra))
            worst = np.maximum(np.abs(ra), np.abs(rb))
            for name, m in (("all pairs", np.ones(len(t), bool)), ("showers sharing a tower", z["shared_tower"].astype(bool))):
                r = dict(species=sp, pairs=name, n=int(m.sum()), readout=ro, mae=z["mae_layer"][m].mean(), floor=z["floor_layer"][m].mean(),
                         med_small=np.median(small[m]), med_large=np.median(large[m]),
                         **{f"within{k}": np.mean(worst[m] < k / 100) for k in (5, 10, 20)})
                rows.append(r)
                md.append(f"| {sp} | {name} ({r['n']:,}) | {lab} | {r['mae']:.4f} | {r['floor']:.4f} | {r['mae'] - r['floor']:.4f} | "
                          f"{100 * r['med_small']:.1f} / {100 * r['med_large']:.1f} % | "
                          f"{100 * r['within5']:.1f} / {100 * r['within10']:.1f} / {100 * r['within20']:.1f} % |")
            w10 = [np.mean(worst[cls == c] < 0.1) for c in CLASSES]
            ms = [np.median(small[cls == c]) for c in CLASSES]
            for c, w, s in zip(CLASSES, w10, ms):
                crows.append(dict(species=sp, readout=ro, overlap=c, pairs=int(np.sum(cls == c)), within10=w, median_small=s))
            axes[0, j].plot(range(5), [100 * w for w in w10], color=col, lw=1.6, marker="o", ms=4, label=lab)
            axes[1, j].plot(range(5), [100 * s for s in ms], color=col, lw=1.6, marker="o", ms=4)
        style(axes[0, j], f"{sp} ({len(t):,} {a.split} pairs)")
        style(axes[1, j], "")
        axes[0, j].set_ylim(0, 100)
        axes[1, j].set_ylim(bottom=0)
        axes[1, j].set_xticks(range(5))
        axes[1, j].set_xticklabels(["0", "10", "20", "30", "40+"])
        axes[1, j].set_xlabel("overlap class (%)", fontsize=9, color=INK2)
    axes[0, 0].set_ylabel("pairs with both shower energies\nwithin 10 % (%)", fontsize=9, color=INK2)
    axes[1, 0].set_ylabel("median |Ê/E − 1| of the\nsmaller shower (%)", fontsize=9, color=INK2)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle(f"Segmentation: the visible energies of the two showers after the split, per readout ({a.split})", fontsize=10,
                 color=INK, x=0.01, ha="left")
    fig.savefig(v.RES / "figures" / f"seg_usability_{a.split}.png", dpi=110, facecolor=SURF)
    plt.close(fig)
    (v.RES / f"seg_usability_{a.split}.md").write_text("\n".join(md) + "\n")
    pd.DataFrame(rows).to_csv(v.RES / f"seg_usability_{a.split}.csv", index=False, float_format="%.6g")
    pd.DataFrame(crows).to_csv(v.RES / f"seg_usability_classes_{a.split}.csv", index=False, float_format="%.6g")
    print("\n".join(md))
    c = pd.DataFrame(crows)
    for sp in SPECIES:
        p = c[c.species == sp].pivot(index="overlap", columns="readout", values="within10")
        print(f"{sp}: both energies within 10 % per class (0/10/20/30/40+): " + " | ".join(
            f"{ro} " + " ".join(f"{100 * p.loc[k, ro]:.0f}" for k in CLASSES) for ro, _, _ in RO))


if __name__ == "__main__":
    main()
