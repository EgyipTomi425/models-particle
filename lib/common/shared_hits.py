"""Split the A+B rows of a combined file into their A and B energies.

A cell hit by both particles is one "A+B" row whose energy is E_A + E_B. The two parts
are looked up in the single-particle source file the pairs were drawn from, and the row
is replaced by a B row (E_B, still the exported row) plus an A copy (E_A, not exported).
The lookup reads the whole source CSV, so its result is cached under lib/cache.
"""

import hashlib
import os
import time

import numpy as np
import pandas as pd

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cache")
KEY_COLUMNS = [
    "incoming_momentum_A",
    "incoming_theta_A",
    "incoming_momentum_B",
    "incoming_theta_B",
]


def _pre_reorganisation_path(path):
    """Where a data file was before the 2026-11-28 reorganisation: directly in its regression-<particle> folder."""
    parts = os.path.abspath(path).split(os.sep)
    i = next((k for k, part in enumerate(parts) if part.startswith("regression-")), None)
    return path if i is None else os.sep.join(parts[: i + 1] + [parts[-1]])


def _cache_path(df, shared_rows, source_paths, key_path=os.path.abspath):
    """Cache file of the split; the key holds the A+B rows and every source file's path, size and modification time."""
    h = hashlib.sha1()
    sub = df.iloc[shared_rows][["event_number", "cellID", "energy"]]
    h.update(np.ascontiguousarray(shared_rows).tobytes())
    h.update(pd.util.hash_pandas_object(sub, index=False).to_numpy().tobytes())
    for path in source_paths:
        st = os.stat(path)
        h.update(f"{key_path(path)}|{st.st_size}|{st.st_mtime_ns}".encode())
    return os.path.join(CACHE_DIR, f"shared_hits_{h.hexdigest()[:16]}.npz")


def _lookup(df, shared_rows, source_paths):
    def rounded_keys(frame):
        return frame[["incoming_momentum", "incoming_theta"]].round(9)

    sources = []
    offset = 0
    for path in source_paths:
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        src = pd.read_csv(
            path,
            usecols=["event_number", "cellID", "energy", "incoming_momentum", "incoming_theta"],
        )
        src["event_number"] = src["event_number"] + offset
        offset = int(src["event_number"].max()) + 1
        sources.append(src)
    src = pd.concat(sources, ignore_index=True)
    del sources
    events = (
        src.groupby("event_number", sort=False)[["incoming_momentum", "incoming_theta"]]
        .first()
        .reset_index()
    )
    shared_events = np.unique(df["event_number"].to_numpy()[shared_rows])
    grouped = df[df["event_number"].isin(shared_events)].groupby("event_number", sort=True)
    if {"source_event_A", "source_event_B"}.issubset(df.columns):
        firsts = grouped[["source_event_A", "source_event_B"]].first()
        pairs = pd.DataFrame(
            {
                "event_number": firsts.index.to_numpy(),
                "src_A": firsts["source_event_A"].to_numpy(),
                "src_B": firsts["source_event_B"].to_numpy(),
            }
        )
    else:
        key = pd.MultiIndex.from_frame(rounded_keys(events))
        ambiguous = key.duplicated(keep=False)
        by_key = pd.Series(events["event_number"].to_numpy()[~ambiguous], index=key[~ambiguous])
        firsts = grouped[KEY_COLUMNS].first()

        def source_event(side):
            return by_key.reindex(
                pd.MultiIndex.from_arrays(
                    [
                        firsts[f"incoming_momentum_{side}"].round(9).to_numpy(),
                        firsts[f"incoming_theta_{side}"].round(9).to_numpy(),
                    ]
                )
            ).to_numpy()

        pairs = pd.DataFrame(
            {
                "event_number": firsts.index.to_numpy(),
                "src_A": source_event("A"),
                "src_B": source_event("B"),
            }
        )
    unmatched = int(pairs[["src_A", "src_B"]].isna().to_numpy().sum())
    if unmatched:
        raise RuntimeError(
            f"{unmatched} A/B particles have no unique source event in {source_paths}; "
            "the combined file was not built from it."
        )
    shared = df.iloc[shared_rows][["event_number", "cellID", "energy"]]
    shared = shared.reset_index(drop=True).merge(pairs, on="event_number", how="left")
    src_energy = src[["event_number", "cellID", "energy"]]
    del src
    for side in ("A", "B"):
        shared = shared.merge(
            src_energy.rename(columns={"event_number": "src_" + side, "energy": "energy_" + side}),
            on=["src_" + side, "cellID"],
            how="left",
        )
    e_a = shared["energy_A"].to_numpy(np.float64)
    e_b = shared["energy_B"].to_numpy(np.float64)
    total = shared["energy"].to_numpy(np.float64)
    bad = (
        ~np.isfinite(e_a)
        | ~np.isfinite(e_b)
        | (
            np.abs(e_a + e_b - total)
            > 5e-9 * np.maximum(1.0, np.abs(total))
        )
    )
    if bad.any():
        raise RuntimeError(
            f"{int(bad.sum())} of {len(bad)} A+B rows do not split exactly into source-event energies."
        )
    return e_a, e_b


def shared_hit_energies(df, source_paths):
    """(row positions, E_A, E_B) of the A+B rows of df."""
    shared_rows = np.flatnonzero(df["particle_origin"].to_numpy() == "A+B")
    if shared_rows.size == 0:
        return shared_rows, np.zeros(0), np.zeros(0)
    missing = [c for c in ["cellID"] + KEY_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"Splitting the A+B rows needs the columns {missing}")
    t0 = time.time()
    path = _cache_path(df, shared_rows, source_paths)
    if not os.path.isfile(path):
        # a split cached before the data files moved into subfolders (same file name, size and modification time)
        old = _cache_path(df, shared_rows, source_paths, _pre_reorganisation_path)
        if os.path.isfile(old):
            path = old
    if os.path.isfile(path):
        cached = np.load(path)
        e_a, e_b = cached["e_a"], cached["e_b"]
        origin = "cache"
    else:
        e_a, e_b = _lookup(df, shared_rows, source_paths)
        os.makedirs(CACHE_DIR, exist_ok=True)
        np.savez(path + ".tmp.npz", e_a=e_a, e_b=e_b)
        os.replace(path + ".tmp.npz", path)
        origin = "source CSV"
    print(
        f"A+B hits split ({origin}): {len(shared_rows):,} rows, E_A share mean "
        f"{np.mean(e_a / np.maximum(e_a + e_b, 1e-30)):.3f} ({time.time() - t0:.1f}s)"
    )
    return shared_rows, e_a, e_b


def separate_shared_hits(df, source_paths):
    """df with every A+B row replaced by a B row (exported) and an A copy (not exported)."""
    shared_rows, e_a, e_b = shared_hit_energies(df, source_paths)
    df = df.copy()
    df["src_row"] = np.arange(len(df), dtype=np.int64)
    df["export_row"] = True
    if shared_rows.size == 0:
        return df
    a_copy = df.iloc[shared_rows].copy()
    a_copy["particle_origin"] = "A"
    a_copy["energy"] = e_a
    a_copy["export_row"] = False
    origin_col = df.columns.get_loc("particle_origin")
    energy_col = df.columns.get_loc("energy")
    df.iloc[shared_rows, origin_col] = "B"
    df.iloc[shared_rows, energy_col] = e_b
    return pd.concat([df, a_copy], ignore_index=True)
