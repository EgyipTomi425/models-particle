"""Particle issue #3: the overlap oracle on A+B pairs built from the 0-80 GeV/c single-particle sample.

The combined datasets cover 0-20 GeV/c only. Here pairs are formed from the single showers of
scripts/readout_single_cells.py (train and val_opt showers of scripts/readout_energy.py only; the test showers are not
touched) in the way the combined files were built: both showers stay at their simulated positions, the cell-Jaccard
overlap J = |cells A and B| / |cells A or B| (cells = tower x layer) is computed for candidate pairs (nearest showers by
energy centroid, and random ones), and 5000 pairs are drawn for each class J = 0, (0, 0.1], (0.1, 0.2], (0.2, 0.3],
plus up to 2000 with J > 0.4. This is done separately for both showers in 0-20, 20-40, 40-80 GeV/c and in 0-80 GeV/c.
For each set: O60, O1, the exact optimum for every C, eta of the named partitions and of the optima with a maximum
channel width. The 0-20 GeV/c set is a check against the combined dataset's own oracle.

    python lib/scripts/readout_oracle_pairs.py [--particle proton]
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))

from lib.readout import oracle as orc  # noqa: E402
from lib.readout import partitions as pt  # noqa: E402

spec = importlib.util.spec_from_file_location("ren", HERE.parent / "readout_energy.py")
ren = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ren)

CACHE = HERE.parents[1] / "cache"
OUT_ROOT = HERE.parents[1] / "readout" / "results"
L = 60
RANGES = {"0-20": (0, 20), "20-40": (20, 40), "40-80": (40, 80.01), "0-80": (0, 80.01)}
CLASSES = (("0", 0.0, 0.0), ("0-10", 0.0, 0.1), ("10-20", 0.1, 0.2), ("20-30", 0.2, 0.3), ("40+", 0.4, 1.0))


def cell_keys(d, dev):
    ptr = torch.as_tensor(d["ptr"].astype(np.int64), device=dev)
    key = ((torch.as_tensor(d["ix"].astype(np.int64), device=dev) * 128 + torch.as_tensor(d["iy"].astype(np.int64), device=dev)) * 64
           + torch.as_tensor(d["k"].astype(np.int64), device=dev))
    return ptr, key


def rows_of(ptr, ids):
    start, stop = ptr[ids], ptr[ids + 1]
    cnt = stop - start
    b = torch.repeat_interleave(torch.arange(len(ids), device=ptr.device), cnt)
    idx = torch.repeat_interleave(start, cnt) + torch.arange(int(cnt.sum()), device=ptr.device) - torch.repeat_interleave(cnt.cumsum(0) - cnt, cnt)
    return b, idx


def jaccard(ptr, key, pairs, chunk=1024):
    out = []
    for s in range(0, len(pairs), chunk):
        p = pairs[s:s + chunk]
        ba, ia = rows_of(ptr, p[:, 0])
        bb, ib = rows_of(ptr, p[:, 1])
        k = torch.cat([ba * (1 << 22) + key[ia], bb * (1 << 22) + key[ib]])
        u, cnt = torch.unique(k, return_counts=True)
        pb = u // (1 << 22)
        inter = torch.zeros(len(p), device=ptr.device).index_add_(0, pb, (cnt == 2).float())
        union = torch.zeros(len(p), device=ptr.device).index_add_(0, pb, torch.ones_like(pb, dtype=torch.float32))
        out.append(inter / union)
    return torch.cat(out)


def oracle_arrays(d, pairs):
    """Shared columns (towers with energy of both showers) x 60 layers, as lib/readout/oracle.py builds them."""
    ptr = d["ptr"]
    rows_a = [np.arange(ptr[i], ptr[i + 1]) for i in pairs[:, 0]]
    rows_b = [np.arange(ptr[j], ptr[j + 1]) for j in pairs[:, 1]]
    ev_a = np.repeat(np.arange(len(pairs)), [len(r) for r in rows_a])
    ev_b = np.repeat(np.arange(len(pairs)), [len(r) for r in rows_b])
    ra, rb = np.concatenate(rows_a), np.concatenate(rows_b)
    col = lambda ev, r: (ev * 128 + d["ix"][r].astype(np.int64)) * 128 + d["iy"][r].astype(np.int64)  # noqa: E731
    ca, cb = col(ev_a, ra), col(ev_b, rb)
    shared = np.intersect1d(np.unique(ca), np.unique(cb))
    sa, sb = np.isin(ca, shared), np.isin(cb, shared)
    pos_a, pos_b = np.searchsorted(shared, ca[sa]), np.searchsorted(shared, cb[sb])
    EA, EB = np.zeros((len(shared), L)), np.zeros((len(shared), L))
    np.add.at(EA, (pos_a, d["k"][ra[sa]].astype(np.int64)), d["e"][ra[sa]].astype(np.float64))
    np.add.at(EB, (pos_b, d["k"][rb[sb]].astype(np.int64)), d["e"][rb[sb]].astype(np.float64))
    E_tot = (np.bincount(ev_a, weights=d["e"][ra].astype(np.float64), minlength=len(pairs))
             + np.bincount(ev_b, weights=d["e"][rb].astype(np.float64), minlength=len(pairs)))
    # direct O60 and O1 per pair, for the two-path check
    cell_a = ca * 64 + d["k"][ra].astype(np.int64)
    cell_b = cb * 64 + d["k"][rb].astype(np.int64)
    both = np.intersect1d(cell_a, cell_b)
    ea = np.zeros(len(both)); eb = np.zeros(len(both))
    ma, mb = np.isin(cell_a, both), np.isin(cell_b, both)
    np.add.at(ea, np.searchsorted(both, cell_a[ma]), d["e"][ra[ma]].astype(np.float64))
    np.add.at(eb, np.searchsorted(both, cell_b[mb]), d["e"][rb[mb]].astype(np.float64))
    o60 = np.bincount(both // (64 * 128 * 128), weights=np.minimum(ea, eb), minlength=len(pairs)) / E_tot
    o1 = np.bincount(shared // (128 * 128), weights=np.minimum(EA.sum(1), EB.sum(1)), minlength=len(pairs)) / E_tot
    return dict(EA=EA, EB=EB, sc_event=shared // (128 * 128), E_tot=E_tot, O60_direct=o60, O1_direct=o1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--particle", default="proton")
    ap.add_argument("--keep", default="0.05")
    ap.add_argument("--per-class", type=int, default=5000)
    ap.add_argument("--classes", nargs="*", default=[c[0] for c in CLASSES],
                    help="J classes to draw; the same classes in every momentum range give the same mix")
    a = ap.parse_args()
    out = OUT_ROOT / (f"oracle_pairs_{a.particle}" + ("" if len(a.classes) == len(CLASSES) else "_classes_" + "_".join(a.classes)))
    out.mkdir(parents=True, exist_ok=True)
    d = dict(np.load(CACHE / f"readout_single_{a.particle}_k{a.keep}.npz"))
    split = ren.split_of(d["event_number"])
    dev = torch.device("cuda")
    ptr, key = cell_keys(d, dev)
    p = d["momentum"]
    n_cells = np.diff(d["ptr"])
    w = d["e"].astype(np.float64)
    ev = np.repeat(np.arange(len(p)), n_cells)
    esum = np.bincount(ev, weights=w)
    cen = np.stack([np.bincount(ev, weights=w * d["ix"]), np.bincount(ev, weights=w * d["iy"])], 1) / esum[:, None]
    e_back = np.bincount(ev, weights=w * (d["k"] >= 26), minlength=len(p))     # energy behind layer 26 (start of the
    #                                                                            combined set's 34-layer back channel)
    rng = np.random.default_rng(0)
    named = {"every layer": np.arange(L + 1), "near uniform": pt.near_uniform(L, 13),
             "ePIC readout, 7 segments": pt.cuts_from_widths([5, 5, 10, 10, 10, 10, 10]),
             "ePIC lfhcal.xml, 8 segments": pt.cuts_from_widths([5, 5, 5, 5, 10, 10, 10, 10])}
    combined = {"proton": "combined_20k_v3_coords", "pion": "combined_20k_v3_coords_pion"}[a.particle]
    W_comb = np.load(CACHE / f"readout_{combined}.npz")["Wm"].mean(0)        # the combined dataset's own oracle
    named["optimum of the combined set"] = pt.optimal_partitions(W_comb, L, 13)[13][1]
    rows, curves = [], {}
    for rname, (lo, hi) in RANGES.items():
        pool = np.flatnonzero((split < 2) & (p >= lo) & (p < hi) & (esum > 0))
        cen_t = torch.as_tensor(cen[pool], device=dev, dtype=torch.float32)
        nn = []
        for s in range(0, len(pool), 4096):
            dd = torch.cdist(cen_t[s:s + 4096], cen_t)
            dd[torch.arange(dd.shape[0], device=dev), torch.arange(s, s + dd.shape[0], device=dev)] = float("inf")
            nn.append(dd.topk(64, largest=False).indices)
        nn = torch.cat(nn).cpu().numpy()
        n_cand = 600_000
        i = rng.integers(len(pool), size=n_cand)
        j = np.where(rng.random(n_cand) < 0.8, nn[i, rng.integers(64, size=n_cand)], rng.integers(len(pool), size=n_cand))
        keep = i != j
        pr = np.unique(np.sort(np.stack([pool[i[keep]], pool[j[keep]]], 1), 1), axis=0)
        J = jaccard(ptr, key, torch.as_tensor(pr, device=dev)).cpu().numpy()
        chosen, counts = [], {}
        for cname, jlo, jhi in [cl for cl in CLASSES if cl[0] in a.classes]:
            m = np.flatnonzero((J == 0) if cname == "0" else ((J > jlo) & (J <= jhi)))
            n_take = min(len(m), a.per_class if cname != "40+" else 2000)
            counts[cname] = (int(len(m)), int(n_take))
            chosen.append(m[rng.permutation(len(m))[:n_take]])
        sel = np.concatenate(chosen)
        pairs = pr[sel]
        flip = rng.random(len(pairs)) < 0.5                                     # random A/B order
        pairs[flip] = pairs[flip][:, ::-1]
        np.savez(out / f"pairs_{rname}.npz", pairs=pairs, J=J[sel])
        arr = oracle_arrays(d, pairs)
        Wm = orc.per_event_costs(arr).cpu().numpy()
        _, _, flat = pt.intervals(L)
        o60_w = Wm[:, flat[np.arange(L), np.arange(1, L + 1)]].sum(1)
        o1_w = Wm[:, flat[0, L]]
        check = float(max(np.abs(o60_w - arr["O60_direct"]).max(), np.abs(o1_w - arr["O1_direct"]).max()))
        W = Wm.mean(0)
        o60, o1 = o60_w.mean(), o1_w.mean()
        eta = lambda cuts: (pt.partition_cost(W, cuts, L) - o60) / (o1 - o60)  # noqa: E731
        dp = pt.optimal_partitions(W, L, L)
        curves[rname] = {C: (v[0] - o60) / (o1 - o60) for C, v in dp.items()}
        row = dict(range=rname, pairs=len(pairs), candidates=len(pr), classes=json.dumps(counts), two_path_check=check,
                   O60=o60, O1=o1, opt13_eta=curves[rname][13], opt13_widths=" ".join(map(str, np.diff(dp[13][1]))),
                   back_energy_share_k26=float(np.mean((e_back[pairs[:, 0]] + e_back[pairs[:, 1]]) /
                                                       (esum[pairs[:, 0]] + esum[pairs[:, 1]]))))
        for lab, cuts in named.items():
            row[f"eta {lab}"] = eta(cuts)
        for Wmax in (6, 8, 10, 12, 15, 20, 25):
            cuts = pt.optimal_partitions(W, L, 13, allowed_widths=range(1, Wmax + 1))[13][1]
            row[f"eta W<={Wmax}"] = eta(cuts)
            row[f"widths W<={Wmax}"] = " ".join(map(str, np.diff(cuts)))
        rows.append(row)
        print(f"{rname} GeV/c: {len(pairs)} pairs (classes {counts}), check {check:.1e}, O60 {o60:.4f}, O1 {o1:.4f}, "
              f"optimum eta {row['opt13_eta']:.3f} widths {row['opt13_widths']}; eta of the combined-set optimum "
              f"{row['eta optimum of the combined set']:.3f}; W<=15 {row['eta W<=15']:.3f}; uniform {row['eta near uniform']:.3f}", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(out / "ranges.csv", index=False, float_format="%.6g")
    (out / "eta_vs_C.json").write_text(json.dumps(curves, indent=0))


if __name__ == "__main__":
    main()
