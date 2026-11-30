"""Overlap oracle of particle issue #3, computed per event on the GPU.

For a layer interval [i, j) the readout cell of a column (tower) sums the energy of the layers i..j-1. The energy of the
two showers that ends up in one readout cell is min(E_A[i:j], E_B[i:j]) per column, and the per-event interval cost is

    W_m(i, j) = sum over columns of min(E_A[i:j], E_B[i:j]) / E_tot,m

The cost of a partition is additive over its channels, O_m(P) = sum_c W_m(a_c, a_{c+1}), and the issue's oracle is the
event mean O(P) = mean_m O_m(P). Only columns that receive energy from both showers contribute.

Conventions:
- energies are the simulated visible energies of the combined file, all deposits (no time cut), as the segmentation
  model receives them;
- the rare A+B rows (a cell whose A and B frames coincide) are split with the source file (common/shared_hits.py);
  the combined file's cell energy is kept exactly and the source file only gives the A:B ratio (the source energies
  can differ from the combined ones in the 7th digit, float32 storage);
- the layer index comes from z (60 tiles from 3662.4 mm, pitch 20.5 mm); the cellID is not used;
- a column is a transverse position (x, y) within one event.
"""

import numpy as np
import pandas as pd
import pyarrow.csv as pv
import torch

from ..common import datasets
from ..common.shared_hits import shared_hit_energies
from .partitions import intervals

Z_FIRST, PITCH, N_LAYERS = 3662.4, 20.5, 60
COLUMNS = ["event_number", "overlap", "cellID", "x", "y", "z", "energy", "particle_origin",
           "incoming_momentum_A", "incoming_momentum_B", "incoming_theta_A", "incoming_theta_B"]


def load_combined(name):
    """The combined A+B hit table of a lib dataset with every A+B row split into an A and a B row.

    Returns (df, number of A+B rows, max relative difference between E_A + E_B from the source and the cell energy).
    """
    ds = datasets.get(name)
    if not ds.exists():
        raise FileNotFoundError(ds.paths)
    parts = [pv.read_csv(p, convert_options=pv.ConvertOptions(include_columns=COLUMNS)).to_pandas() for p in ds.paths]
    df = pd.concat(parts, ignore_index=True)
    e_before = df.groupby("event_number").energy.sum()
    rows, e_a, e_b = shared_hit_energies(df, ds.source_paths)
    mismatch = 0.0
    if rows.size:
        total = df.energy.to_numpy(np.float64)[rows]
        mismatch = float(np.max(np.abs(e_a + e_b - total) / total))
        scale = total / (e_a + e_b)                       # keep the cell energy, take the A:B ratio from the source
        a_copy = df.iloc[rows].copy()
        a_copy["particle_origin"] = "A"
        a_copy["energy"] = e_a * scale
        df.iloc[rows, df.columns.get_loc("particle_origin")] = "B"
        df.iloc[rows, df.columns.get_loc("energy")] = total - e_a * scale
        df = pd.concat([df, a_copy], ignore_index=True)
    e_after = df.groupby("event_number").energy.sum()
    assert set(df.particle_origin.unique()) <= {"A", "B"}
    assert np.allclose(e_after.reindex(e_before.index).to_numpy(), e_before.to_numpy(), rtol=1e-12, atol=0.0), \
        "splitting the A+B rows changed the event energies"
    return df, int(rows.size), mismatch


def column_layer_arrays(df):
    """Dense (column, layer) energies of A and B for the columns that both showers reach, plus per-event quantities.

    Returns a dict with
      EA, EB      (n_shared, 60) float64: energy of A and B in every layer of every shared column
      sc_event    (n_shared,) int64: event index of each shared column
      E_tot       (M,) float64: visible energy of the event (A + B, all columns)
      O60_direct  (M,) float64: sum over cells of min(E_A, E_B) / E_tot, computed from the cells directly
      O1_direct   (M,) float64: sum over columns of min(sum E_A, sum E_B) / E_tot, computed from the columns directly
      profile     (60,) float64: mean over events of the fraction of E_tot per layer
      event_number, overlap, p_A, p_B, D (energy-weighted distance of the A and B centroids, mm)
    """
    ev_num, m = np.unique(df.event_number.to_numpy(), return_inverse=True)
    M = len(ev_num)
    z = df.z.to_numpy(np.float64)
    k = np.rint((z - Z_FIRST) / PITCH).astype(np.int64)
    assert k.min() >= 0 and k.max() < N_LAYERS, (k.min(), k.max())
    assert np.abs(z - (Z_FIRST + PITCH * k)).max() < 0.05, "z is not on the layer grid"
    e = df.energy.to_numpy(np.float64)
    assert np.all(e >= 0)
    is_a = (df.particle_origin == "A").to_numpy()
    col = pd.DataFrame({"m": m, "x": np.rint(df.x.to_numpy() * 100).astype(np.int64),
                        "y": np.rint(df.y.to_numpy() * 100).astype(np.int64)}).groupby(["m", "x", "y"], sort=True).ngroup().to_numpy()
    n_col = col.max() + 1
    col_event = np.zeros(n_col, dtype=np.int64)
    col_event[col] = m
    E_tot = np.bincount(m, weights=e, minlength=M)
    a_col = np.bincount(col, weights=np.where(is_a, e, 0.0), minlength=n_col)
    b_col = np.bincount(col, weights=np.where(is_a, 0.0, e), minlength=n_col)
    # independent paths for the two ends of the oracle scale
    cell = col * N_LAYERS + k
    a_cell = np.bincount(cell, weights=np.where(is_a, e, 0.0), minlength=n_col * N_LAYERS)
    b_cell = np.bincount(cell, weights=np.where(is_a, 0.0, e), minlength=n_col * N_LAYERS)
    O60_direct = np.bincount(np.repeat(col_event, N_LAYERS), weights=np.minimum(a_cell, b_cell), minlength=M) / E_tot
    O1_direct = np.bincount(col_event, weights=np.minimum(a_col, b_col), minlength=M) / E_tot
    del a_cell, b_cell
    shared = (a_col > 0) & (b_col > 0)
    sc_id = np.full(n_col, -1, dtype=np.int64)
    sc_id[shared] = np.arange(shared.sum())
    rows = sc_id[col] >= 0
    EA = np.zeros((shared.sum(), N_LAYERS))
    EB = np.zeros((shared.sum(), N_LAYERS))
    np.add.at(EA, (sc_id[col[rows & is_a]], k[rows & is_a]), e[rows & is_a])
    np.add.at(EB, (sc_id[col[rows & ~is_a]], k[rows & ~is_a]), e[rows & ~is_a])
    profile = np.bincount(m * N_LAYERS + k, weights=e, minlength=M * N_LAYERS).reshape(M, N_LAYERS)
    profile = (profile / E_tot[:, None]).mean(0)
    # per-event quantities
    first = df.groupby(m, sort=True).first()
    w_a, w_b = np.where(is_a, e, 0.0), np.where(is_a, 0.0, e)
    cen = {}
    for s, w in (("A", w_a), ("B", w_b)):
        sw = np.bincount(m, weights=w, minlength=M)
        cen[s] = np.stack([np.bincount(m, weights=w * df[c].to_numpy(np.float64), minlength=M) for c in "xyz"], 1) / sw[:, None]
    D = np.linalg.norm(cen["A"] - cen["B"], axis=1)
    return dict(EA=EA, EB=EB, sc_event=col_event[shared], E_tot=E_tot, O60_direct=O60_direct, O1_direct=O1_direct,
                profile=profile, event_number=ev_num, overlap=first.overlap.to_numpy(np.int64),
                p_A=first.incoming_momentum_A.to_numpy(np.float64), p_B=first.incoming_momentum_B.to_numpy(np.float64),
                D=D, n_columns=int(n_col), n_shared=int(shared.sum()))


def per_event_costs(arr, device="cuda", chunk=150_000):
    """W_m(i, j) for every event and all L(L+1)/2 intervals: (M, 1830) float64 tensor on `device`.

    Interval sums are prefix-sum differences; an interval in which a shower has no deposit is set to exactly 0 (counted
    with integer prefix sums of the occupied layers), so rounding cannot create a spurious overlap.
    """
    I, J, _ = intervals(N_LAYERS)
    I = torch.as_tensor(I, device=device)
    J = torch.as_tensor(J, device=device)
    M = len(arr["E_tot"])
    inv_e = torch.as_tensor(1.0 / arr["E_tot"], device=device)
    Wm = torch.zeros((M, I.numel()), dtype=torch.float64, device=device)
    for s in range(0, len(arr["sc_event"]), chunk):
        ev = torch.as_tensor(arr["sc_event"][s:s + chunk], device=device)
        d = []
        for E in (arr["EA"], arr["EB"]):
            x = torch.as_tensor(E[s:s + chunk], device=device)
            P = torch.nn.functional.pad(x.cumsum(1), (1, 0))
            N = torch.nn.functional.pad((x > 0).cumsum(1), (1, 0))
            v = P[:, J] - P[:, I]
            v[(N[:, J] - N[:, I]) == 0] = 0.0
            d.append(v)
        mins = torch.minimum(d[0], d[1]).clamp_min_(0.0)
        Wm.index_add_(0, ev, mins * inv_e[ev][:, None])
        del d, mins
    return Wm


def per_event_costs_reference(arr, events):
    """The same W_m(i, j) for a few events on the CPU, with direct interval sums (a matrix of interval indicators)."""
    I, J, _ = intervals(N_LAYERS)
    ind = ((np.arange(N_LAYERS)[:, None] >= I[None, :]) & (np.arange(N_LAYERS)[:, None] < J[None, :])).astype(np.float64)
    out = np.zeros((len(events), I.size))
    for r, mev in enumerate(events):
        sel = arr["sc_event"] == mev
        a, b = arr["EA"][sel] @ ind, arr["EB"][sel] @ ind
        out[r] = np.minimum(a, b).sum(0) / arr["E_tot"][mev]
    return out


def evaluate(w, cuts, L=N_LAYERS):
    """Costs of many partitions at once: w (..., n_intervals) tensor, cuts (P, C+1) tensor -> (..., P)."""
    _, _, flat = intervals(L)
    flat = torch.as_tensor(flat, device=cuts.device)
    idx = flat[cuts[:, :-1], cuts[:, 1:]]                 # (P, C)
    return w[..., idx].sum(-1)
