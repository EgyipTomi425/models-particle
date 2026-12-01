"""Particle issue #3, phase I on the balanced pairs: the model-free costs of every layer interval and the shortlist.

On the train pairs of a balanced pair set (lib/pairgen), for all L(L+1)/2 = 1830 intervals [i, j) of the 60 layers and
every event, the three additive costs of the issue (section 3.2) are computed. In every tower, with E_A,l and E_B,l
the energies of A and B in layer l, E_l = E_A,l + E_B,l and S = sum over the interval:
- W_ov(i, j)    = sum over towers of min(S_A, S_B) / E_tot: energy that the channel mixes (the oracle O);
- W_var-f(i, j) = sum over towers of sum_l E_l (f_l - f_bar)^2 / E_tot, with f_l = E_A,l / E_l and f_bar = S_A / S: the
  energy-weighted spread of the A share inside the channel, which a channel-level answer cannot follow;
- W_shape(i, j) = sum over towers of sum_l (E_l - S / w)^2 / E_tot^2, w = j - i: how far the uniform broadcast is from the
  true longitudinal profile inside the channel.
All three are additive over the channels of a partition, so dynamic programming finds the exact optimum of any
weighted sum. The shortlist (issue section 3.5) holds:
- the optima of O + l1 * W_var-f + l2 * W_shape on a grid of weights that lie on the Pareto front of the three costs;
- the three analytic baselines: near uniform, front-dense geometric widths, equal energy quantiles of the mean
  longitudinal profile.
Per event it also keeps O60, O1 and the control flag O1 = 0 (no tower shared by A and B, so no partition mixes
anything).

    python lib/scripts/readout13_oracle.py [--set pp_k0.2]
Output: lib/readout/results/readout13/<set>/ (oracle_train.npz, shortlist.csv, pareto.csv)
"""

import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lib.pairgen import readout as ro  # noqa: E402
from lib.readout import partitions as pt  # noqa: E402

L = 60
RES = Path(__file__).resolve().parents[1] / "readout" / "results" / "readout13"


def log(t0, msg):
    print(f"[{time.time() - t0:7.1f} s] {msg}", flush=True)


def costs(cells, n_owner, chunk_pairs=1500, col_chunk=60_000, device="cuda"):
    """Per event (n_owner, 1830) W_ov, W_var-f, W_shape (float64, numpy) and E_tot, the layer profile."""
    I, J, _ = pt.intervals(L)
    I_t, J_t = torch.as_tensor(I, device=device), torch.as_tensor(J, device=device)
    w_t = (J_t - I_t).double()
    out = {k: np.zeros((n_owner, len(I))) for k in ("ov", "var", "shape")}
    E_tot = np.zeros(n_owner)
    profile = np.zeros((n_owner, L))
    bounds = {s: np.searchsorted(cells[s]["owner"], np.arange(0, n_owner + chunk_pairs, chunk_pairs)) for s in ("A", "B")}
    for ci, o0 in enumerate(range(0, n_owner, chunk_pairs)):
        o1 = min(o0 + chunk_pairs, n_owner)
        parts = {}
        for s in ("A", "B"):
            a, b = bounds[s][ci], bounds[s][ci + 1]
            parts[s] = {k: v[a:b] for k, v in cells[s].items()}
        owner = np.concatenate([parts["A"]["owner"], parts["B"]["owner"]])
        tower = np.concatenate([parts[s]["ix"] * 128 + parts[s]["iy"] for s in ("A", "B")])
        k = np.concatenate([parts["A"]["k"], parts["B"]["k"]])
        e = np.concatenate([parts["A"]["e"], parts["B"]["e"]])
        is_a = np.concatenate([np.ones(len(parts["A"]["k"]), bool), np.zeros(len(parts["B"]["k"]), bool)])
        col_key, col = np.unique(owner * (1 << 14) + tower, return_inverse=True)
        col_owner = col_key >> 14
        EA = np.zeros((len(col_key), L))
        EB = np.zeros((len(col_key), L))
        np.add.at(EA, (col[is_a], k[is_a]), e[is_a])
        np.add.at(EB, (col[~is_a], k[~is_a]), e[~is_a])
        E_tot[o0:o1] = np.bincount(owner - o0, e, minlength=o1 - o0)
        profile[o0:o1] = np.bincount((owner - o0) * L + k, e, minlength=(o1 - o0) * L).reshape(-1, L)
        acc = {key: torch.zeros((o1 - o0, len(I)), dtype=torch.float64, device=device) for key in out}
        for c0 in range(0, len(col_key), col_chunk):
            ea = torch.as_tensor(EA[c0:c0 + col_chunk], device=device)
            eb = torch.as_tensor(EB[c0:c0 + col_chunk], device=device)
            ev = torch.as_tensor(col_owner[c0:c0 + col_chunk] - o0, device=device)
            et = ea + eb
            pad = lambda x: torch.nn.functional.pad(x.cumsum(1), (1, 0))  # noqa: E731
            PA, PB, NA, NB = pad(ea), pad(eb), pad((ea > 0).double()), pad((eb > 0).double())
            Q = pad(torch.where(et > 0, ea * ea / torch.where(et > 0, et, torch.ones_like(et)), torch.zeros_like(et)))
            P2 = pad(et * et)
            SA, SB = PA[:, J_t] - PA[:, I_t], PB[:, J_t] - PB[:, I_t]
            SA[(NA[:, J_t] - NA[:, I_t]) == 0] = 0.0          # exact zero where a shower has no deposit
            SB[(NB[:, J_t] - NB[:, I_t]) == 0] = 0.0
            S = SA + SB
            ov = torch.minimum(SA, SB)
            var = (Q[:, J_t] - Q[:, I_t]) - torch.where(S > 0, SA * SA / torch.where(S > 0, S, torch.ones_like(S)), torch.zeros_like(S))
            shape = (P2[:, J_t] - P2[:, I_t]) - S * S / w_t
            acc["ov"].index_add_(0, ev, ov)
            acc["var"].index_add_(0, ev, var.clamp_min_(0.0))
            acc["shape"].index_add_(0, ev, shape.clamp_min_(0.0))
            del SA, SB, S, ov, var, shape, PA, PB, NA, NB, Q, P2
        et_t = torch.as_tensor(E_tot[o0:o1], device=device)
        out["ov"][o0:o1] = (acc["ov"] / et_t[:, None]).cpu().numpy()
        out["var"][o0:o1] = (acc["var"] / et_t[:, None]).cpu().numpy()
        out["shape"][o0:o1] = (acc["shape"] / (et_t * et_t)[:, None]).cpu().numpy()
        del acc
    return out, E_tot, profile


def pareto(points):
    """Indices of the non-dominated rows (all coordinates: smaller is better)."""
    keep = []
    for i, p in enumerate(points):
        dominated = np.any(np.all(points <= p, 1) & np.any(points < p, 1))
        if not dominated:
            keep.append(i)
    return np.array(keep)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", default="pp_k0.2")
    ap.add_argument("--C", type=int, default=13)
    ap.add_argument("--n-short", type=int, default=12)
    a = ap.parse_args()
    t0 = time.time()
    out = RES / a.set
    out.mkdir(parents=True, exist_ok=True)
    P, cells, _, _ = ro.side_cells(a.set, ("train",))
    log(t0, f"{len(P):,} train pairs, {len(cells['A']['k']) + len(cells['B']['k']):,} cells")
    per, E_tot, prof = costs(cells, len(P))
    log(t0, "per-event interval costs done")
    I, J, _ = pt.intervals(L)
    W = {}
    for key in per:
        m = np.full((L + 1, L + 1), np.nan)
        m[I, J] = per[key].mean(0)
        W[key] = m
    is_1 = (J - I) == 1
    O60_ev = per["ov"][:, is_1].sum(1)
    O1_ev = per["ov"][:, (I == 0) & (J == L)][:, 0]
    control = O1_ev == 0
    O60, O1 = W["ov"][I[is_1], J[is_1]].sum(), W["ov"][0, L]
    log(t0, f"O60 {O60:.5f}, O1 {O1:.5f}; control events (no shared tower) {control.mean():.3f}")
    profile = (prof / E_tot[:, None]).mean(0)
    np.savez(out / "oracle_train.npz", W_ov=W["ov"], W_var=W["var"], W_shape=W["shape"], O60=O60, O1=O1,
             O60_ev=O60_ev, O1_ev=O1_ev, control=control, profile=profile, pair=P["pair"].to_numpy())

    def three(cuts):
        return [sum(W[key][cuts[c], cuts[c + 1]] for c in range(len(cuts) - 1)) for key in ("ov", "var", "shape")]

    # optima of weighted sums; the weights are relative to each cost's range between 60 layers and 1 channel
    scale = {}
    for key in W:
        lo = sum(W[key][i, i + 1] for i in range(L))
        scale[key] = W[key][0, L] - lo
    cand = {}
    grid = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
    for l1 in grid:
        for l2 in grid:
            comb = W["ov"] / scale["ov"] + l1 * W["var"] / scale["var"] + l2 * W["shape"] / scale["shape"]
            cuts = pt.optimal_partitions(comb[I, J], L, a.C)[a.C][1]
            cand.setdefault(tuple(int(c) for c in cuts), (l1, l2))
    rows = []
    for cuts, (l1, l2) in cand.items():
        o, v, s = three(cuts)
        rows.append(dict(name=f"DP l_var={l1:g} l_shape={l2:g}", widths=" ".join(map(str, np.diff(cuts))), O=o,
                         eta=(o - O60) / (O1 - O60), W_var=v, W_shape=s, kind="dp"))
    df = pd.DataFrame(rows)
    front = pareto(df[["O", "W_var", "W_shape"]].to_numpy())
    df["pareto"] = False
    df.loc[front, "pareto"] = True
    df.to_csv(out / "pareto.csv", index=False)
    f = df[df.pareto].sort_values("O").reset_index(drop=True)
    if len(f) > a.n_short:                       # spread over the front: evenly in the order of O
        f = f.iloc[np.unique(np.rint(np.linspace(0, len(f) - 1, a.n_short)).astype(int))]
    base = []
    for name, cuts in (("near uniform", pt.near_uniform(L, a.C)),
                       ("front-dense geometric (ratio 1.25)", pt.geometric(L, a.C, 1.25)),
                       ("equal energy quantiles", pt.equal_quantiles(profile, a.C))):
        o, v, s = three(cuts)
        base.append(dict(name=name, widths=" ".join(map(str, np.diff(cuts))), O=o, eta=(o - O60) / (O1 - O60), W_var=v,
                         W_shape=s, kind="baseline", pareto=False))
    short = pd.concat([f, pd.DataFrame(base)], ignore_index=True)
    short.to_csv(out / "shortlist.csv", index=False)
    log(t0, f"{len(cand)} distinct optima, {len(front)} on the Pareto front; shortlist {len(short)}:")
    print(short[["name", "widths", "eta", "W_var", "W_shape", "pareto"]].to_string(index=False))


if __name__ == "__main__":
    main()
