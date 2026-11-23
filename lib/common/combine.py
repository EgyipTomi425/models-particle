"""Rebuild a combined A+B hit file with the translated and local coordinate columns.

The event pairs of an existing combined file are kept. Each combined event is matched
to its two source events by (incoming_momentum, incoming_theta), and the rows are then
assembled the way generate_mixed_dataset_fast in
robi/preprocess/create-combined-dataset.ipynb assembles them: the outer merge also keys
on the local and translated coordinates, so a cell hit by both particles becomes one A
row and one B row unless the two particle frames coincide.
"""

import time

import numpy as np
import pandas as pd

from .coords import local_from_translated

HIT_COLUMNS = [
    "event_number",
    "cellID",
    "x",
    "y",
    "z",
    "x_local",
    "y_local",
    "z_local",
    "x_trans",
    "y_trans",
    "z_trans",
    "energy",
    "earliest_contribution_time",
]
EVENT_COLUMNS = ["incoming_momentum", "incoming_momentum_bin", "incoming_theta", "incoming_phi"]
MERGE_KEYS = [
    "new_event_id",
    "cellID",
    "x",
    "y",
    "z",
    "x_local",
    "y_local",
    "z_local",
    "x_trans",
    "y_trans",
    "z_trans",
]
OUTPUT_COLUMNS = [
    "event_number",
    "overlap",
    "cellID",
    "x",
    "y",
    "z",
    "x_local",
    "y_local",
    "z_local",
    "x_trans",
    "y_trans",
    "z_trans",
    "energy",
    "particle_origin",
    "earliest_contribution_time_A",
    "earliest_contribution_time_B",
    "incoming_momentum_A",
    "incoming_momentum_B",
    "incoming_momentum_bin_A",
    "incoming_momentum_bin_B",
    "incoming_theta_A",
    "incoming_theta_B",
    "incoming_phi_A",
    "incoming_phi_B",
]


def _log(t0, message):
    print(f"[{time.time() - t0:7.1f}s] {message}", flush=True)


def recover_pairs(combined, source_events):
    """(new_event_id, event_A, event_B, overlap) of every combined event."""
    firsts = combined.groupby("event_number", sort=True).first()
    key = pd.MultiIndex.from_frame(source_events[["incoming_momentum", "incoming_theta"]])
    ambiguous = key.duplicated(keep=False)
    lookup = pd.Series(source_events.index.to_numpy()[~ambiguous], index=key[~ambiguous])

    def side(label):
        found = lookup.reindex(
            pd.MultiIndex.from_arrays(
                [
                    firsts[f"incoming_momentum_{label}"].to_numpy(),
                    firsts[f"incoming_theta_{label}"].to_numpy(),
                ]
            )
        ).to_numpy()
        if np.isnan(found.astype(np.float64)).any():
            raise RuntimeError(
                f"{int(np.isnan(found.astype(np.float64)).sum())} particle {label} events "
                "have no unique source event; the combined file was not built from this source."
            )
        found = found.astype(np.int64)
        phi = source_events.loc[found, "incoming_phi"].to_numpy()
        if not np.array_equal(phi, firsts[f"incoming_phi_{label}"].to_numpy()):
            raise RuntimeError(f"incoming_phi_{label} differs from the matched source event")
        return found

    return pd.DataFrame(
        {
            "new_event_id": firsts.index.to_numpy(np.int64),
            "event_A": side("A"),
            "event_B": side("B"),
            "overlap": firsts["overlap"].to_numpy(np.int64),
        }
    )


def assemble(pairs, hits, source_events):
    """generate_mixed_dataset_fast steps 3-6 for the given pairs (then fillna(0))."""
    globals_ = source_events.reset_index()
    for label in ("A", "B"):
        pairs = pairs.merge(
            globals_, left_on=f"event_{label}", right_on="event_number", how="left"
        )
        pairs = pairs.rename(columns={c: f"{c}_{label}" for c in EVENT_COLUMNS})
        pairs = pairs.drop(columns=["event_number"])

    sides = []
    for label in ("A", "B"):
        side = pairs[["new_event_id", f"event_{label}"]].merge(
            hits, left_on=f"event_{label}", right_on="event_number", how="inner"
        )
        side = side.rename(
            columns={
                "energy": f"energy_{label}",
                "earliest_contribution_time": f"earliest_contribution_time_{label}",
            }
        ).drop(columns=[f"event_{label}", "event_number"])
        sides.append(side)
    merged = pd.merge(sides[0], sides[1], on=MERGE_KEYS, how="outer")
    del sides

    has_a = merged["energy_A"].notna().to_numpy()
    has_b = merged["energy_B"].notna().to_numpy()
    merged["particle_origin"] = np.where(has_a & has_b, "A+B", np.where(has_a, "A", "B"))
    merged["energy"] = merged["energy_A"].fillna(0) + merged["energy_B"].fillna(0)
    shared_split = merged.loc[has_a & has_b, ["energy_A", "energy_B"]].to_numpy()

    cols = [
        "new_event_id",
        "overlap",
        "incoming_momentum_A",
        "incoming_momentum_B",
        "incoming_momentum_bin_A",
        "incoming_momentum_bin_B",
        "incoming_theta_A",
        "incoming_theta_B",
        "incoming_phi_A",
        "incoming_phi_B",
    ]
    out = merged.merge(pairs[cols], on="new_event_id", how="left")
    out = out.rename(columns={"new_event_id": "event_number"})[OUTPUT_COLUMNS]
    return out.fillna(0), shared_split


def validate_against(new, old, t0):
    """Same cells and cell energies per combined event as the file the pairs came from."""
    key_new = new.groupby(["event_number", "cellID"], sort=True)["energy"].sum()
    key_old = old.groupby(["event_number", "cellID"], sort=True)["energy"].sum()
    if not key_new.index.equals(key_old.index):
        raise RuntimeError(
            f"cell sets differ: {len(key_new.index.difference(key_old.index))} new-only, "
            f"{len(key_old.index.difference(key_new.index))} old-only (event, cellID) pairs"
        )
    rel = np.abs(key_new.to_numpy() - key_old.to_numpy()) / np.maximum(key_old.to_numpy(), 1e-30)
    if rel.max() > 1e-9:
        raise RuntimeError(f"cell energies differ, max relative deviation {rel.max():.2e}")

    grouped = new.groupby(["event_number", "cellID"], sort=True)["particle_origin"]
    owner_new = np.where(grouped.size().to_numpy() > 1, "A+B", grouped.first().to_numpy())
    grouped = old.groupby(["event_number", "cellID"], sort=True)["particle_origin"]
    if (grouped.size().to_numpy() > 1).any():
        raise RuntimeError("the old combined file has repeated (event, cell) rows")
    mismatch = int((owner_new != grouped.first().to_numpy()).sum())
    if mismatch:
        raise RuntimeError(f"{mismatch} cells changed particle ownership")
    _log(
        t0,
        f"validated: {len(key_new):,} (event, cell) pairs, identical ownership, "
        f"max relative cell-energy deviation {rel.max():.1e}",
    )


def check_frames(hits, source_events, n_events=200, seed=0):
    """Recompute trans/local from x, y, z for a sample of source events (Robi's formula)."""
    rng = np.random.default_rng(seed)
    sample = rng.choice(source_events.index.to_numpy(), size=n_events, replace=False)
    sub = hits[hits["event_number"].isin(sample)]
    worst = 0.0
    for ev, g in sub.groupby("event_number"):
        z0 = g["z"].min()
        first = g[g["z"] == z0]
        x0 = np.average(first["x"], weights=first["energy"])
        y0 = np.average(first["y"], weights=first["energy"])
        dx, dy, dz = g["x"] - x0, g["y"] - y0, g["z"] - z0
        theta, phi = source_events.loc[ev, ["incoming_theta", "incoming_phi"]]
        loc = local_from_translated(dx, dy, dz, theta, phi)
        for got, want in zip(
            ("x_trans", "y_trans", "z_trans", "x_local", "y_local", "z_local"),
            (dx, dy, dz, *loc),
        ):
            worst = max(worst, float(np.abs(g[got] - want).max()))
    if worst > 1e-6:
        raise RuntimeError(
            f"trans/local columns do not follow the formula (max |dev| {worst:.3e} mm)"
        )
    return worst


def build(combined_path, source_path, out_path, chunk_rows=2_000_000):
    t0 = time.time()
    _log(t0, f"reading {source_path}")
    src = pd.read_csv(source_path, usecols=HIT_COLUMNS + EVENT_COLUMNS)
    source_events = src.groupby("event_number", sort=True)[EVENT_COLUMNS].first()
    hits = src[HIT_COLUMNS]
    del src
    _log(t0, f"source: {len(hits):,} hits, {len(source_events):,} events")
    worst = check_frames(hits, source_events)
    _log(t0, f"trans/local columns reproduce Robi's formula (max |dev| {worst:.1e} mm)")

    _log(t0, f"reading {combined_path}")
    old = pd.read_csv(
        combined_path,
        usecols=[
            "event_number", "overlap", "cellID", "energy", "particle_origin",
            "incoming_momentum_A", "incoming_momentum_B",
            "incoming_theta_A", "incoming_theta_B", "incoming_phi_A", "incoming_phi_B",
        ],
    )
    pairs = recover_pairs(old, source_events)
    _log(t0, f"recovered {len(pairs):,} event pairs")

    new, shared = assemble(pairs, hits, source_events)
    del hits
    n_shared = int((new["particle_origin"] == "A+B").sum())
    n_shared_old = int((old["particle_origin"] == "A+B").sum())
    equal = int((shared[:, 0] == shared[:, 1]).sum()) if n_shared else 0
    _log(
        t0,
        f"assembled {len(new):,} rows (old file {len(old):,}); A+B rows {n_shared:,} "
        f"(old {n_shared_old:,}), of which {equal:,} have E_A == E_B",
    )
    validate_against(new, old, t0)
    del old

    for start in range(0, len(new), chunk_rows):
        new.iloc[start : start + chunk_rows].to_csv(
            out_path, mode="w" if start == 0 else "a", header=start == 0, index=False
        )
        _log(t0, f"written {min(start + chunk_rows, len(new)):,}/{len(new):,} rows")
    _log(t0, f"done: {out_path}")
    return new
