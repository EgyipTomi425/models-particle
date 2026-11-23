import os

import numpy as np
import pandas as pd

from . import coords


def load_hits(paths, nrows=None):
    """The hit CSV(s) in source row order, event numbers made unique across files."""
    frames = []
    offset = 0
    for path in paths:
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        df = pd.read_csv(path, nrows=nrows)
        df["event_number"] = df["event_number"] + offset
        offset = int(df["event_number"].max()) + 1
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    if nrows is not None:
        df = df[df["event_number"] != df["event_number"].max()].reset_index(drop=True)
    print(f"Hits: {len(df):,} rows, {df['event_number'].nunique():,} combined events")
    return df


def event_centroid_columns(df, system="absolute"):
    """Energy-weighted A and B shower centroids of each combined event, one value per hit.

    The column names carry the coordinate system's suffix (none for absolute).
    """
    system = coords.get(system)
    _, inverse = np.unique(df["event_number"].to_numpy(np.int64), return_inverse=True)
    n_events = int(inverse.max()) + 1
    energy = df["energy"].to_numpy(np.float64)
    is_a = df["particle_origin"].to_numpy() == "A"

    def centroid(weights):
        total = np.bincount(inverse, weights=weights, minlength=n_events)
        denom = np.where(total > 0.0, total, np.nan)
        return np.stack(
            [
                np.bincount(
                    inverse, weights=weights * df[a].to_numpy(np.float64), minlength=n_events
                )
                / denom
                for a in system.columns
            ],
            axis=1,
        )

    c_a = centroid(np.where(is_a, energy, 0.0))
    c_b = centroid(np.where(is_a, 0.0, energy))
    suffix = system.centroid_suffix
    columns = {}
    for label, c in (("A", c_a), ("B", c_b)):
        for i, axis in enumerate(("x", "y", "z")):
            columns[f"centroid_{label}_{axis}{suffix}"] = c[inverse, i]
    columns[f"centroid_AB_distance{suffix}"] = np.sqrt(((c_a - c_b) ** 2).sum(axis=1))[inverse]
    return columns


def all_centroid_columns(df):
    """Centroid columns in every coordinate system the table carries."""
    columns = {}
    for name, system in coords.SYSTEMS.items():
        if all(c in df.columns for c in system.columns):
            columns.update(event_centroid_columns(df, name))
    return columns


def export_csv(paths, out_path, columns, nrows=None, chunk_size=500_000, drop_columns=()):
    """Stream the source CSV back out with the given per-hit columns appended."""
    n_hits = len(next(iter(columns.values())))
    drop_columns = set(drop_columns)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    written = 0
    first = True
    for path in paths:
        for chunk in pd.read_csv(path, chunksize=chunk_size, nrows=nrows):
            k = min(len(chunk), n_hits - written)
            if k <= 0:
                break
            chunk = chunk.iloc[:k]
            if drop_columns:
                chunk = chunk.drop(columns=list(drop_columns), errors="ignore")
            for name, values in columns.items():
                chunk[name] = np.round(values[written : written + k], 6)
            chunk.to_csv(out_path, mode="w" if first else "a", header=first, index=False)
            first = False
            written += k
    if written != n_hits:
        raise RuntimeError(f"Row-count mismatch on export: {written} written, {n_hits} expected.")
    print(f"CSV saved: {out_path} ({written:,} rows, {len(columns)} added columns)")
