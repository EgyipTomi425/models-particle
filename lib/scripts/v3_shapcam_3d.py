"""All-event 3D detector views of the v3 x-y networks' cell-level Shap-CAM (extended write-up only; the old models' view:
lib/common/detector_views.save_slices_3d, six depth slices, every point a detector cell with the mean of its per-hit
values over the events).

Cell-level Shap-CAM as in xy_shapcam.py: segmentation exact with the slots fixed; momentum and angle by permutation
sampling over the cells behind the x-y blocks. A token's value is spread over its channel's layers (value / width) and
every event's map is scaled to its largest |value|. Test split, one species, the four readouts.

    python lib/scripts/v3_shapcam_3d.py --species proton [--pairs 300] [--showers 150] [--orders 64]
Output: lib/readout/results/v3/figures/3d_<species>_<task>_<readout>.png and 3d_<species>_<task>_energy.png
"""

import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import v3_train as v  # noqa: E402
import xy_shapcam as xs  # noqa: E402

from lib.common import detector_views as dv  # noqa: E402

Z_FIRST, PITCH = 3662.4, 20.5
TASK_HU = {"seg": "szegmentáció (döntöttség)", "energy": "impulzus", "angle": "polárszög"}
LABEL = {"60": "60 réteg", "hw1": "hw#1, 13 csatorna", "epic7": "ePIC 7 (5,5,10,…)", "f7": "7 csatorna 5/10/15"}


def merged_cells(pb, i):
    """(ix, iy, k, e) of pair i's cells in the order of PairBatches.batch(..., merge=True)."""
    p = pb.pairs[torch.tensor([i], device="cuda")]
    ba, ia, iya, ka, ea = pb.s.rows(p[:, 0])
    bb, ib, iyb, kb, eb = pb.s.rows(p[:, 1])
    b, ix, iy, k = torch.cat([ba, bb]), torch.cat([ia, ib]), torch.cat([iya, iyb]), torch.cat([ka, kb])
    e = torch.cat([ea, eb])
    key = ((b * 128 + ix) * 128 + iy) * 64 + k
    u, inv = torch.unique(key, return_inverse=True)
    es = torch.zeros(len(u), dtype=torch.float64, device="cuda").index_add_(0, inv, e)
    return ((u // (128 * 64)) % 128).cpu().numpy(), ((u // 64) % 128).cpu().numpy(), (u % 64).cpu().numpy(), es.cpu().numpy()


def per_cell(tb, phi, cuts):
    ct = tb["cell_tok"].cpu().numpy()
    width = np.diff(cuts)[tb["tok_c"].cpu().numpy()]
    val = (phi.detach().double().cpu().numpy() / width)[ct]
    return val / max(np.abs(val).max(), 1e-30)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--species", default="proton")
    ap.add_argument("--pairs", type=int, default=300)
    ap.add_argument("--showers", type=int, default=150)
    ap.add_argument("--orders", type=int, default=64)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    t0 = time.time()
    out = v.RES / "figures"
    out.mkdir(parents=True, exist_ok=True)
    sh = v.Showers(a.species)
    pos_mm = sh.pos.double().cpu().numpy() * 1000.0
    rng = np.random.default_rng(a.seed)
    tab = pq.read_table(v.PAIRS / f"pairs_{v.PAIR_SET[a.species]}" / "part-00000.parquet").to_pandas()
    pairs = np.stack([sh.index_of(tab.event_a.to_numpy()), sh.index_of(tab.event_b.to_numpy())], 1)
    pb, sb = v.PairBatches(sh, pairs), v.SingleBatches(sh)
    seg_ids = [int(i) for i in rng.choice(np.flatnonzero(tab.split.to_numpy() == "test"), a.pairs, replace=False)]
    sh_ids = [int(i) for i in rng.choice(np.flatnonzero(sh.split == 2), a.showers, replace=False)]
    for task, ids in (("seg", seg_ids), ("energy", sh_ids), ("angle", sh_ids)):
        xyz, energy, vals = [], [], {}
        for n, i in enumerate(ids):
            if task == "seg":
                ix, iy, k, e = merged_cells(pb, i)
            else:
                lo, hi = int(sh.ptr[i]), int(sh.ptr[i + 1])
                ix, iy, k = (t[lo:hi].long().cpu().numpy() for t in (sh.ix, sh.iy, sh.k))
                e = sh.e[lo:hi].double().cpu().numpy()
            xyz.append(np.stack([pos_mm[0][ix, iy], pos_mm[1][ix, iy], Z_FIRST + PITCH * k], 1))
            energy.append(e)
            for ro, widths in v.READOUTS.items():
                ck = v.CK / a.species / f"{task}_{ro}.pt"
                if not ck.exists():
                    continue
                if (task, ro) not in vals:
                    vals[task, ro] = []
                net = getattr(main, "_cache", {}).get((task, ro))
                if net is None:
                    net = v.make_model(task, len(widths))
                    net.load_state_dict(torch.load(ck, map_location="cuda"))
                    net.eval()
                    main._cache = {**getattr(main, "_cache", {}), (task, ro): net}
                cuts = np.concatenate([[0], np.cumsum(widths)])
                sel = torch.tensor([i], device="cuda")
                if task == "seg":
                    tb = pb.batch(sel, cuts, merge=True)
                    phi, _, _ = xs.seg_shapcam(net, tb, pb.pos, pb.exists)
                else:
                    tb = sb.batch(sel, cuts)
                    phi, _ = xs.reg_shapcam(net, tb, sb.pos, a.orders, a.seed + n)
                if len(tb["cell_tok"]) != len(e):
                    raise RuntimeError("cell order of the token batch and the display differ")
                vals[task, ro].append(per_cell(tb, phi, cuts))
            if (n + 1) % 50 == 0:
                v.log(t0, f"{task}: {n + 1} events")
        X, E = np.concatenate(xyz), np.concatenate(energy)
        agg = dv.aggregate(X[:, 0], X[:, 1], X[:, 2], "absolute")
        what = f"{len(ids)} {'pár' if task == 'seg' else 'zápor'}, {a.species}, teszt"
        dv.save_slices_3d(agg, E, E, f"Leadott energia ({what})", "energia (GeV), összeg", str(out / f"3d_{a.species}_{task}_energy.png"),
                          "absolute", signed=False, summed=True)
        for (t, ro), vv in vals.items():
            dv.save_slices_3d(agg, np.concatenate(vv), E, f"x-y, {LABEL[ro]}: Shap-CAM, {TASK_HU[t]} ({what})",
                              "Shap-CAM (előjeles, eseményenként skálázva), átlag", str(out / f"3d_{a.species}_{t}_{ro}.png"),
                              "absolute", signed=True)
        v.log(t0, f"{task}: views written")
        main._cache = {}


if __name__ == "__main__":
    main()
