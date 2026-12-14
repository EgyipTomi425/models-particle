"""Where the 60-layer momentum and angle networks look, in the shower's own frame (particle issue #6, Norbi's request).

From the dashboard table of the 60-layer readout (v3_dashboard.py, lib/cache/dashboard_v3/v3_<species>_60/): the
showers of the test pairs with p in [P_LO, P_HI) GeV/c and theta in [TH_LO, TH_HI) degrees whose energy lies at least
5 towers from the detector edge (energy-weighted distance, as v3_reliability.py); each shower of a pair separately
(its regression maps were computed on the shower alone).
Frame of each shower (as the local frame of the dashboard guide): origin P0 = the energy centroid of its first layer
with hits, w along the true direction, u in the polar plane (along e_theta), v along e_phi; rho = sqrt(u^2 + v^2).
Per hit: the energy share, and the share of the shower's |map| (Grad-CAM, Shap-CAM; a token's value split over its
hits by energy; for 60 layers a token is one cell).
Note: the momentum and angle Shap-CAM has the layers as players; within a layer a layer's value is split over its cells by
energy, so its transverse (u, v) distribution follows the energy by construction. Only Grad-CAM carries transverse
information of its own.

    python lib/scripts/v3_cam_60.py [--species pion] [--p 40 50] [--theta 20.5 21.5]
Output: lib/readout/results/v3/figures/cam60_<species>.png, lib/readout/results/v3/cam60_<species>.csv (radial shares)
"""

import argparse
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3_train as v  # noqa: E402

DASH = v.LIB / "cache" / "dashboard_v3"
MAPS = {"energy_absolute_gradcam": ("momentum", "Grad-CAM"), "energy_absolute_shapcam": ("momentum", "Shap-CAM"),
        "angle_absolute_gradcam": ("polar angle", "Grad-CAM"), "angle_absolute_shapcam": ("polar angle", "Shap-CAM")}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--species", default="pion")
    ap.add_argument("--p", type=float, nargs=2, default=(40.0, 50.0))
    ap.add_argument("--theta", type=float, nargs=2, default=(20.5, 21.5), help="degrees")
    a = ap.parse_args()
    sp = a.species
    t0, t1 = np.radians(a.theta)
    cols = ", ".join(MAPS)
    q = f"""SELECT event_number, particle_origin o, x, y, z, energy,
        CASE WHEN particle_origin = 'A' THEN incoming_momentum_A ELSE incoming_momentum_B END p,
        CASE WHEN particle_origin = 'A' THEN incoming_theta_A ELSE incoming_theta_B END th,
        CASE WHEN particle_origin = 'A' THEN incoming_phi_A ELSE incoming_phi_B END ph, {cols}
        FROM read_parquet('{DASH}/v3_{sp}_60/part-*.parquet')
        WHERE (particle_origin = 'A' AND incoming_momentum_A >= {a.p[0]} AND incoming_momentum_A < {a.p[1]}
               AND incoming_theta_A >= {t0} AND incoming_theta_A < {t1})
           OR (particle_origin = 'B' AND incoming_momentum_B >= {a.p[0]} AND incoming_momentum_B < {a.p[1]}
               AND incoming_theta_B >= {t0} AND incoming_theta_B < {t1})"""
    con = duckdb.connect()
    con.execute("SET threads TO 32")
    h = con.execute(q).df()
    # containment: the shower's event number from the pair table, its edge distance from the x-y cache
    tab = pq.read_table(v.PAIRS / f"pairs_{v.PAIR_SET[sp]}" / "part-00000.parquet", columns=["pair", "event_a", "event_b"]).to_pandas()
    tab = tab.set_index("pair")
    ev = np.where(h.o.values == "A", tab.event_a.reindex(h.event_number).values, tab.event_b.reindex(h.event_number).values)
    allev = np.load(v.DATA / sp / "event_number.npy")
    idx = np.searchsorted(allev, ev)
    if not np.array_equal(allev[idx], ev):
        raise SystemExit("a shower is missing from the x-y cache")
    h["edge"] = np.load(v.CK / f"edge_{sp}.npy")[idx]
    h["sid"] = h.event_number.astype(np.int64) * 2 + (h.o.values == "B")
    h = h[h.edge >= 5].reset_index(drop=True)
    sid = h.sid.values
    # frame
    th, ph = h.th.values.astype(np.float64), h.ph.values.astype(np.float64)
    x, y, z, e = (h[c].values.astype(np.float64) for c in ("x", "y", "z", "energy"))
    g = pd.DataFrame({"sid": sid, "z": z})
    z0 = g.groupby("sid").z.transform("min").values
    first = np.isclose(z, z0)
    E0 = pd.Series(e * first).groupby(sid).transform("sum").values
    px = pd.Series(e * first * x).groupby(sid).transform("sum").values / E0
    py = pd.Series(e * first * y).groupby(sid).transform("sum").values / E0
    dx, dy, dz = x - px, y - py, z - z0
    w = dx * np.sin(th) * np.cos(ph) + dy * np.sin(th) * np.sin(ph) + dz * np.cos(th)
    u = dx * np.cos(th) * np.cos(ph) + dy * np.cos(th) * np.sin(ph) - dz * np.sin(th)
    vv = -dx * np.sin(ph) + dy * np.cos(ph)
    rho = np.hypot(u, vv)
    # per-hit shares (a cell's map value split over its hits by energy)
    cell = pd.Series(e).groupby([sid, x, y, z]).transform("sum").values
    shares = {"energy": e / pd.Series(e).groupby(sid).transform("sum").values}
    for c in MAPS:
        att = np.abs(h[c].values.astype(np.float64) * e / cell)
        tot = pd.Series(att).groupby(sid).transform("sum").values
        shares[c] = np.where(tot > 0, att / np.where(tot > 0, tot, 1), 0.0)
    n_sh = len(np.unique(sid))
    print(f"{sp}: {n_sh} contained showers, p {a.p[0]:g}-{a.p[1]:g} GeV/c, theta {a.theta[0]:g}-{a.theta[1]:g} deg; {len(h):,} hits", flush=True)
    # radial shares: per shower the share within rho, averaged over showers
    edges_r = np.array([0, 10, 25, 50, 75, 100, 150, 200, 300, 1e9])
    rb = np.digitize(rho, edges_r) - 1
    rows = []
    for name, s in shares.items():
        per = pd.DataFrame({"sid": sid, "rb": rb, "s": s}).groupby(["sid", "rb"]).s.sum().unstack(fill_value=0.0)
        per = per.reindex(columns=range(len(edges_r) - 1), fill_value=0.0)
        mean = per.mean(0).values
        mean_rho = float((pd.Series(s * rho).groupby(sid).sum()).mean())
        rows.append(dict(map=name, mean_rho_mm=mean_rho, **{f"rho_{edges_r[i]:g}_{edges_r[i + 1]:g}": mean[i] for i in range(len(mean))}))
    # within each layer: the map's mean rho against the energy's mean rho of the same layer (removes the depth weighting;
    # 0 by construction for Shap-CAM), weighted by the layer's share of the map, mean over showers
    lay = pd.DataFrame({"sid": sid, "z": z, "rho": rho, **{k: v_ for k, v_ in shares.items()}})
    for name in shares:
        if name == "energy":
            continue
        gsum = lay.groupby(["sid", "z"])
        m_rho = (lay[name] * lay.rho).groupby([lay.sid, lay.z]).sum() / gsum[name].sum().replace(0, np.nan)
        e_rho = (lay["energy"] * lay.rho).groupby([lay.sid, lay.z]).sum() / gsum["energy"].sum()
        wgt = gsum[name].sum()
        d = ((m_rho - e_rho) * wgt).groupby(level=0).sum() / wgt.groupby(level=0).sum()
        next(r for r in rows if r["map"] == name)["within_layer_delta_rho_mm"] = float(d.mean())
    rad = pd.DataFrame(rows)
    rad["map"] = rad["map"].replace({"energy": "energy deposit", **{k: f"{t} {m}" for k, (t, m) in MAPS.items()}})
    # per layer after the shower's first layer: the share of each map and of the energy, in three depth ranges
    lz_all = np.round((z - z0) / 20.5).astype(int)
    for name, row in zip(shares, rows):
        prof = pd.DataFrame({"sid": sid, "l": lz_all, "s": shares[name]}).groupby(["sid", "l"]).s.sum().unstack(fill_value=0).mean(0)
        for lo_, hi_ in ((0, 9), (10, 49), (50, 59)):
            row[f"layers_{lo_}_{hi_}"] = float(prof.loc[(prof.index >= lo_) & (prof.index <= hi_)].sum())
    rad = pd.DataFrame(rows)
    rad["map"] = rad["map"].replace({"energy": "energy deposit", **{k: f"{t} {m}" for k, (t, m) in MAPS.items()}})
    rad.to_csv(v.RES / f"cam60_{sp}.csv", index=False, float_format="%.6g")
    print(rad[["map", "mean_rho_mm", "within_layer_delta_rho_mm", "layers_0_9", "layers_10_49", "layers_50_59"]].to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    wb, ub = np.arange(-50, 1350, 25.0), np.arange(-300, 301, 25.0)
    fig = plt.figure(figsize=(17, 9.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.9])
    HE, _, _ = np.histogram2d(w, u, bins=[wb, ub], weights=shares["energy"] / n_sh)
    HE = HE.T
    ok = HE > 1e-3 * HE.max()
    from matplotlib.colors import TwoSlopeNorm
    for r, task in enumerate(("momentum", "polar angle")):
        ax = fig.add_subplot(gs[r, 0])
        im0 = ax.pcolormesh(wb, ub, np.where(ok, HE / HE.max(), np.nan), norm=LogNorm(1e-3, 1), cmap="viridis")
        ax.set_title("energy deposit (relative to its peak, log)", fontsize=10)
        ax.set_xlabel("depth along the shower axis w (mm)")
        ax.set_ylabel("transverse u (mm)")
        fig.colorbar(im0, ax=ax, shrink=0.8)
        c = next(k for k, (t, mm) in MAPS.items() if t == task and mm == "Grad-CAM")
        H, _, _ = np.histogram2d(w, u, bins=[wb, ub], weights=shares[c] / n_sh)
        ratio = np.where(ok, H.T / np.where(HE > 0, HE, 1), np.nan)
        ax = fig.add_subplot(gs[r, 1])
        im = ax.pcolormesh(wb, ub, np.log2(ratio), norm=TwoSlopeNorm(0, -2, 2), cmap="RdBu_r")
        ax.set_title(f"{task}: Grad-CAM share ÷ energy share", fontsize=10)
        ax.set_xlabel("depth along the shower axis w (mm)")
        fig.colorbar(im, ax=ax, shrink=0.8, ticks=[-2, -1, 0, 1, 2], format=lambda t, _: f"×{2.0 ** t:g}")
        # Shap-CAM per layer (its players), with the energy share per layer
        c = next(k for k, (t, mm) in MAPS.items() if t == task and mm == "Shap-CAM")
        ax = fig.add_subplot(gs[r, 2])
        lz = np.round((z - z0) / 20.5).astype(int)
        for name, lab, col_, ls in (("energy", "energy share", "#555", "-"), (c, "|Shap-CAM| share", "#2a78d6", "-"),
                                     (next(k for k, (t, mm) in MAPS.items() if t == task and mm == "Grad-CAM"), "Grad-CAM share", "#eb6834", "--")):
            prof = pd.DataFrame({"sid": sid, "l": lz, "s": shares[name]}).groupby(["sid", "l"]).s.sum().unstack(fill_value=0).mean(0)
            ax.plot(prof.index, prof.values, color=col_, ls=ls, lw=2, label=lab)
        ax.set_xlim(0, 59)
        ax.set_xlabel("layer after the shower's first layer")
        ax.set_ylabel("share per layer (mean over showers)")
        ax.set_title(f"{task}: per layer", fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
    for r, task in enumerate(("momentum", "polar angle")):
        ax = fig.add_subplot(gs[r, 3])
        rcols = [c for c in rad.columns if c.startswith("rho_")]
        cumE = np.cumsum(rad.iloc[0][rcols].values.astype(float))
        ax.plot(np.minimum(edges_r[1:], 400), cumE, color="#555", lw=2, label="energy deposit")
        for c, (t, m) in MAPS.items():
            if t != task:
                continue
            row = rad[rad["map"] == f"{t} {m}"].iloc[0]
            ax.plot(np.minimum(edges_r[1:], 400), np.cumsum(row[rcols].values.astype(float)),
                    color="#eb6834" if m == "Grad-CAM" else "#2a78d6", lw=2, ls="-" if m == "Grad-CAM" else "--", label=m)
        ax.set_xlim(0, 400)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("distance from the shower axis ρ (mm)")
        ax.set_ylabel("share within ρ (mean over showers)")
        dr = rad[rad["map"].str.startswith(task)].set_index("map").within_layer_delta_rho_mm
        ax.set_title(f"{task}: share within ρ of the axis\nwithin a layer: Grad-CAM's mean ρ − the energy's\n"
                     f"= {dr[f'{task} Grad-CAM']:+.1f} mm", fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9, loc="lower right")
    fig.suptitle(f"{sp}, 60-layer networks: where they look, relative to where the energy is (mean of {n_sh} contained showers, "
                 f"p {a.p[0]:g}–{a.p[1]:g} GeV/c, θ {a.theta[0]:g}–{a.theta[1]:g}°)\nGrad-CAM map: red = more weight than the energy share, "
                 "blue = less. Shap-CAM has the layers as players (within a layer it follows the energy), so it is shown per layer.", fontsize=11)
    fig.savefig(v.RES / "figures" / f"cam60_{sp}.png", dpi=110)


if __name__ == "__main__":
    main()
