"""Train/validation split of the combined events without shared source particles.

The combined file reuses single-particle events: 40,650 A/B slots hold only ~28,000
distinct showers, so a split by combined event puts ~40 % of the validation particles
into training as well. Here the combined events are grouped by the connected components
of "shares a source particle" and whole components go to validation, so no shower is
seen on both sides. The one giant component stays in training.
"""

import numpy as np
import pandas as pd

KEY_COLUMNS = (
    "incoming_momentum_A",
    "incoming_theta_A",
    "incoming_momentum_B",
    "incoming_theta_B",
)


def _components(a, b, n):
    parent = np.arange(n)

    def find(i):
        root = i
        while parent[root] != root:
            root = parent[root]
        while parent[i] != root:
            parent[i], i = root, parent[i]
        return root

    for i, j in zip(a, b):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
    return np.array([find(i) for i in range(n)])


def validation_events(df, val_fraction, seed):
    """Boolean Series over the sorted event numbers: True for validation.

    A table with a "split" column (e.g. the balanced pair sets of lib/pairgen) brings its own split:
    the events marked "val" are the validation events and nothing is drawn.
    """
    if "split" in df.columns:
        is_val = df.groupby("event_number", sort=True)["split"].first() == "val"
        print(f"Given split: {int(is_val.sum()):,} validation / {int((~is_val).sum()):,} other events")
        return is_val
    missing = [c for c in KEY_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"The grouped split needs the columns {missing}")
    firsts = df.groupby("event_number", sort=True)[list(KEY_COLUMNS)].first()
    keys = pd.concat(
        [
            pd.DataFrame(
                {"p": firsts[f"incoming_momentum_{s}"], "t": firsts[f"incoming_theta_{s}"]}
            )
            for s in ("A", "B")
        ],
        ignore_index=True,
    )
    particle = pd.MultiIndex.from_frame(keys).factorize()[0]
    n_events = len(firsts)
    comp = _components(particle[:n_events], particle[n_events:], particle.max() + 1)
    event_comp = comp[particle[:n_events]]
    labels, sizes = np.unique(event_comp, return_counts=True)
    target = int(round(val_fraction * n_events))
    rng = np.random.default_rng(seed)
    chosen = set()
    total = 0
    for idx in rng.permutation(len(labels)):
        if total >= target:
            break
        if total + sizes[idx] <= target:
            chosen.add(labels[idx])
            total += sizes[idx]
    is_val = np.isin(event_comp, list(chosen))
    print(
        f"Grouped split: {int(is_val.sum()):,} validation / {int((~is_val).sum()):,} training "
        f"combined events, {len(labels):,} source-particle components (largest "
        f"{sizes.max():,} events, kept in training); no shower on both sides"
    )
    return pd.Series(is_val, index=firsts.index)
