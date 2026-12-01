"""Figures and tables of a balanced pair set written by lib/pairgen (balanced_pairs).

Reads <out>/pairs.csv, availability.csv, allocation.csv and summary.json and writes, next to them:
- report.md: pairs per split and class (selected and target), cells filled, shower reuse, and which classes exist where;
- pairs_per_cell.png: selected train pairs per momentum cell (bin A x bin B);
- pairs_per_cell_by_class.png: the same for each overlap class (small multiples, one colour scale);
- available_class30_40.png: exact number of train pairs with J in (0.2, 0.4] per momentum cell (log scale);
- momentum_marginal.png: how often each 1-GeV/c bin occurs among the selected showers (A and B together).

    python lib/scripts/pairs_report.py --out lib/cache/pairgen_out/pp_k0.2
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

NB = 80
INK = "#1f2933"


def grid(df, value, same):
    """80 x 80 matrix (row = bin of A, column = bin of B); same-species cells are mirrored."""
    m = np.full((NB, NB), np.nan)
    for r in df.itertuples():
        v = getattr(r, value)
        m[r.bin_a, r.bin_b] = v
        if same:
            m[r.bin_b, r.bin_a] = v
    return m


def heat(ax, m, title, label, log=False, vmin=None, vmax=None):
    data = np.log10(np.where(m > 0, m, np.nan)) if log else m
    im = ax.imshow(data, origin="lower", cmap="Blues", vmin=vmin, vmax=vmax, interpolation="nearest",
                   extent=(0, NB, 0, NB))
    ax.set_title(title, fontsize=10, color=INK)
    ax.set_xlabel("momentum of B (GeV/c)", color=INK)
    ax.set_ylabel("momentum of A (GeV/c)", color=INK)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(label, color=INK)
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    summ = json.loads((out / "summary.json").read_text())
    same = summ["same_species"]
    pairs = pd.read_csv(out / "pairs.csv")
    av = pd.read_csv(out / "availability.csv")
    al = pd.read_csv(out / "allocation.csv")
    classes = sorted(al.overlap.unique())
    lines = [f"# Balanced pairs: {out.name}", "",
             f"Stores: A = `{summ['store_a']}`, B = `{summ['store_b']}`; {'same' if same else 'two'} species; "
             f"{summ['pairs']} pairs requested; momentum from {summ['pmin']} GeV/c; classes 0-{summ['max_class']} %; "
             f"each shower at most {summ['reuse']} times where possible; seed {summ['seed']}.", ""]
    # per split and class
    lines += ["| split | showers (A / B) | pairs enumerated | selected | " + " | ".join(f"class {c} %" for c in classes) + " |",
              "|---|---|---|---|" + "---|" * len(classes)]
    for s, d in summ["splits"].items():
        sel = pairs[pairs.split == s].overlap.value_counts()
        cells = " | ".join(f"{sel.get(c, 0)} ({t})" for c, t in zip(classes, d["class_targets"]))
        lines.append(f"| {s} | {d['row_showers']} / {d['column_showers']} | {d['pairs_enumerated']:,} | {d['selected']} "
                     f"(target {d['target']}) | {cells} |")
    lines += ["", "In brackets: the target of the class, i.e. equal shares, except for a class that cannot reach its share "
                  "(then all its candidates that fit).", ""]
    # cells
    for s in summ["splits"]:
        g = pairs[pairs.split == s].groupby(["bin_a", "bin_b"]).size() if not same else \
            pairs[pairs.split == s].assign(lo=lambda x: np.minimum(x.bin_a, x.bin_b), hi=lambda x: np.maximum(x.bin_a, x.bin_b)) \
            .groupby(["lo", "hi"]).size()
        n_cells = NB * (NB + 1) // 2 if same else NB * NB
        n_cells -= 0 if summ["pmin"] <= 0 else (int(summ["pmin"]) * (2 * NB - int(summ["pmin"]) + 1) // 2 if same
                                                else NB * NB - (NB - int(summ["pmin"])) ** 2)
        lines.append(f"- {s}: {len(g)} of {n_cells} momentum cells have pairs; pairs per cell min {g.min()}, max {g.max()}; "
                     f"shower reuse histogram (0, 1, 2, ... times) {summ['splits'][s]['reuse_histogram']}.")
    # where the high classes exist (train availability, exact)
    tr = av[av.split == "train"]
    lines += ["", "Exact numbers of train pairs per class over all momentum cells (availability, before selection):", "",
              "| class | pairs | cells with at least 1 | cells with at least 22 |", "|---|---|---|---|"]
    for c in sorted(tr.overlap.unique()):
        t = tr[tr.overlap == c]
        if t.pairs.sum() == 0:
            continue
        lines.append(f"| {c} % | {t.pairs.sum():,} | {(t.pairs > 0).sum()} | {(t.pairs >= 22).sum()} |")
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # figures (train split)
    t = pairs[pairs.split == "train"]
    if same:
        t = t.assign(bin_a=np.minimum(t.bin_a, t.bin_b), bin_b=np.maximum(t.bin_a, t.bin_b))
    cnt = t.groupby(["bin_a", "bin_b"]).size().rename("n").reset_index()
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    heat(ax, grid(cnt, "n", same), "Selected train pairs per momentum cell", "pairs", vmin=0)
    fig.tight_layout()
    fig.savefig(out / "pairs_per_cell.png", dpi=130)
    plt.close(fig)

    byc = t.groupby(["bin_a", "bin_b", "overlap"]).size().rename("n").reset_index()
    vmax = max(1, byc.n.max())
    fig, axes = plt.subplots(1, len(classes), figsize=(3.4 * len(classes), 3.4), sharey=True)
    for ax, c in zip(np.atleast_1d(axes), classes):
        im = ax.imshow(grid(byc[byc.overlap == c], "n", same), origin="lower", cmap="Blues", vmin=0, vmax=vmax,
                       interpolation="nearest", extent=(0, NB, 0, NB))
        lo = "J = 0" if c == 0 else f"{(c - 10) / 100:.1f} < J ≤ {c / 100:.1f}"
        ax.set_title(f"class {c} % ({lo})", fontsize=9, color=INK)
        ax.set_xlabel("p of B (GeV/c)", color=INK)
    np.atleast_1d(axes)[0].set_ylabel("p of A (GeV/c)", color=INK)
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02, label="train pairs")
    fig.suptitle("Selected train pairs per momentum cell and overlap class", color=INK)
    fig.savefig(out / "pairs_per_cell_by_class.png", dpi=110, bbox_inches="tight")
    plt.close(fig)

    hi = tr[tr.overlap.isin([30, 40])].groupby(["bin_a", "bin_b"]).pairs.sum().rename("n").reset_index()
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    heat(ax, grid(hi, "n", same), "Train pairs available with 0.2 < J ≤ 0.4 (all pairs counted)", "log10 pairs", log=True)
    fig.tight_layout()
    fig.savefig(out / "available_class30_40.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.4))
    for s, col in (("train", "#1d4e89"), ("val", "#4f8fc0"), ("test", "#9cc3e4")):
        u = pairs[pairs.split == s]
        h = np.bincount(np.concatenate([u.bin_a, u.bin_b]), minlength=NB)
        ax.plot(np.arange(NB) + 0.5, h / max(1, h.sum()) * NB, color=col, lw=2, label=s)
    ax.axhline(1.0, color="#7b8794", lw=1, ls="--")
    ax.set_xlabel("momentum bin (GeV/c)", color=INK)
    ax.set_ylabel("share × 80 (1 = uniform)", color=INK)
    ax.set_title("How often each 1-GeV/c bin occurs among the selected showers", color=INK, fontsize=10)
    ax.legend(frameon=False)
    ax.grid(axis="y", color="#e4e7eb")
    fig.tight_layout()
    fig.savefig(out / "momentum_marginal.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
