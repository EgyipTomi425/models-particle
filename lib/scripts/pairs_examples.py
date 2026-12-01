"""Example A+B events of a balanced pair set (lib/pairgen), assembled from the shower store, with event displays.

For one reproducible random train pair per overlap class, the cells of A and B are merged as a readout would see them:
- a cell hit by both showers holds E_A + E_B;
- its target is the energy-weighted A fraction f_A.
The script prints a table of these events and draws them in two views:
- transverse: x-y of the hit cells;
- longitudinal: z against the transverse distance from the event's energy centroid.
A, B and shared cells have their own colours; the marker area grows with log energy.

    python lib/scripts/pairs_examples.py --set pp_k0.2 [--pmin-high 10]
Output: lib/pairgen/results/<set>/examples.png and examples.csv
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LIB = Path(__file__).resolve().parents[1]
STORE = {"p": "proton", "pi": "pion", "e": "electron"}
COL_A, COL_B, COL_AB, INK = "#0072B2", "#E69F00", "#1f1f1f", "#1f2933"   # Okabe-Ito blue / orange, near-black


def species(set_name):
    s = set_name.split("_k")[0]
    for a in ("pi", "p", "e"):
        if s.startswith(a) and s[len(a):] in ("pi", "p", "e"):
            return STORE[a], STORE[s[len(a):]]
    raise ValueError(set_name)


def cells(d, i):
    s, t = d["ptr"][i], d["ptr"][i + 1]
    key = (d["ix"][s:t].astype(np.int64) * 128 + d["iy"][s:t]) * 64 + d["k"][s:t]
    return key, d["e"][s:t].astype(np.float64)


def merge(da, ia, db, ib):
    ka, ea = cells(da, ia)
    kb, eb = cells(db, ib)
    keys = np.union1d(ka, kb)
    EA = np.zeros(len(keys))
    EB = np.zeros(len(keys))
    EA[np.searchsorted(keys, ka)] = ea
    EB[np.searchsorted(keys, kb)] = eb
    ix, iy, k = keys // (128 * 64), (keys // 64) % 128, keys % 64
    pos = da["pos"]
    return dict(x=pos[0, ix, iy], y=pos[1, ix, iy], z=3662.4 + 20.5 * k, EA=EA, EB=EB)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", default="pp_k0.2")
    ap.add_argument("--keep", default="0.2")
    ap.add_argument("--pmin-high", type=float, default=10.0,
                    help="for the 20-40 %% classes, both momenta above this (GeV/c), where these classes exist")
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    sa, sb = species(a.set)
    da = dict(np.load(LIB / "cache" / f"readout_single_{sa}_k{a.keep}.npz"))
    db = da if sb == sa else dict(np.load(LIB / "cache" / f"readout_single_{sb}_k{a.keep}.npz"))
    pairs = pd.read_csv(LIB / "cache" / "pairgen_out" / a.set / "pairs.csv")
    tr = pairs[pairs.split == "train"]
    rng = np.random.default_rng(a.seed)
    rows, events = [], []
    for c in (0, 10, 20, 30, 40):
        g = tr[tr.overlap == c]
        if c >= 20:
            g = g[(g.momentum_a > a.pmin_high) & (g.momentum_b > a.pmin_high)]
        r = g.iloc[rng.integers(len(g))]
        ev = merge(da, int(r.index_a), db, int(r.index_b))
        shared = (ev["EA"] > 0) & (ev["EB"] > 0)
        E = ev["EA"] + ev["EB"]
        rows.append(dict(overlap=c, momentum_a=round(r.momentum_a, 2), momentum_b=round(r.momentum_b, 2), cells_a=int(r.cells_a),
                         cells_b=int(r.cells_b), shared_cells=int(shared.sum()), merged_cells=len(E), jaccard=round(r.jaccard, 3),
                         E_a_MeV=round(ev["EA"].sum() * 1e3, 1), E_b_MeV=round(ev["EB"].sum() * 1e3, 1),
                         energy_in_shared_cells=round(E[shared].sum() / E.sum(), 3),
                         mixed_energy=round(np.minimum(ev["EA"], ev["EB"]).sum() / E.sum(), 4)))
        events.append((c, r, ev, shared))
    t = pd.DataFrame(rows)
    out = LIB / "pairgen" / "results" / a.set
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "examples.csv", index=False)
    print(t.to_string(index=False))

    fig, axes = plt.subplots(2, 5, figsize=(19, 7.6), gridspec_kw=dict(height_ratios=[1, 1]))
    for j, (c, r, ev, shared) in enumerate(events):
        E = ev["EA"] + ev["EB"]
        size = 4 + 14 * np.log10(1 + E / 1e-4)
        cx, cy = np.average(ev["x"], weights=E), np.average(ev["y"], weights=E)
        groups = ((ev["EB"] > 0) & ~shared, COL_B, "B only"), ((ev["EA"] > 0) & ~shared, COL_A, "A only"), (shared, COL_AB, "A and B")
        for m, col, lab in groups:
            axes[0, j].scatter(ev["x"][m], ev["y"][m], s=size[m], c=col, alpha=0.55, linewidths=0, label=lab)
            rr = np.hypot(ev["x"][m] - cx, ev["y"][m] - cy)
            axes[1, j].scatter(ev["z"][m], rr, s=size[m], c=col, alpha=0.55, linewidths=0)
        lo = "J = 0" if c == 0 else f"{(c - 10) / 100:.1f} < J ≤ {c / 100:.1f}"
        axes[0, j].set_title(f"class {c} % ({lo}), J = {r.jaccard:.3f}\np_A = {r.momentum_a:.1f}, p_B = {r.momentum_b:.1f} GeV/c",
                             fontsize=9.5, color=INK)
        axes[0, j].set_xlabel("x (mm)", color=INK)
        axes[1, j].set_xlabel("z (mm)", color=INK)
        axes[0, j].set_aspect("equal", adjustable="datalim")
        axes[1, j].set_xlim(3640, 4895)
    axes[0, 0].set_ylabel("y (mm)", color=INK)
    axes[1, 0].set_ylabel("distance from the energy centroid (mm)", color=INK)
    axes[0, 0].legend(loc="upper left", fontsize=8, frameon=False, markerscale=1.5)
    fig.suptitle(f"Example train events of {a.set}: transverse view (top) and depth (bottom); marker area grows with log energy",
                 color=INK)
    fig.tight_layout()
    fig.savefig(out / "examples.png", dpi=110)
    print(f"written to {out / 'examples.png'}")


if __name__ == "__main__":
    main()
