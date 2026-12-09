"""Parquet tables of the 2M pair sets (particle issue #5) from the generator's outputs, and the issue's checks.

Inputs: the generator folder (lib/pairgen/plan_pairs: <gen>/<dataset>/{pairs,allocation}.csv, summary.json,
<gen>/events_<species>.csv) and the shower datasets <out>/<species>_showers_2m (scripts/pack_showers.py).
Outputs in <out>:
  pairs_<dataset>/part-00000.parquet, _manifest.json, allocation.csv, summary.json   one row per pair
  events_<species>/part-00000.parquet, _manifest.json                                 one row per shower: its set
  checks.json                                                                         the checks below
Pair table, in the conventions of the hit tables (particle issue #4: smallest integer types, dictionary-encoded
strings, ZSTD level 9, manifest with SHA-256; derivable values not stored):
  pair int32         0 .. N-1, ordered by set (train, val, test), within a set in a fixed random order;
  split string       train / val / test;
  event_a, event_b   int32, event_number in the shower datasets of species A and B (A: the first species of the
                     dataset's name; for one species the A/B order is random);
  bin_a, bin_b       uint8, momentum bin floor(p), 0..79 (bin i of the issue is bin + 1);
  cells_a, cells_b   hit cells of A and of B; shared: cells hit by both (smallest integer type that holds them);
  overlap            uint8 class: 0 (J = 0), 10, 20, 30 for J in (0, 10], (10, 20], (20, 30] %, 40 for J > 30 %;
                     J = shared / (cells_a + cells_b - shared).
Events table: event_number int32, split string; every shower of the species, in the same set in every dataset.
Checks (the issue's list and the format):
  1. pairs per (set, combination, class) equal the generator's targets (classes 0, 10, 20) and its summary;
  2. no shower in two sets: every pair's showers are in the pair's set by the events table, for all datasets;
  3. the events table: per momentum bin and set exactly the quotas (round(0.15 n) for val and test, the rest train);
  4. no repeated pair, and A != B for one species;
  5. the shared and hit cells of a sample of pairs recounted from the shower Parquet tables (cells matched by position
     x, y, z: one cell can carry two cellIDs, see pairs2m_store.py);
  6. uses per shower (how often a shower appears in the pairs), overall, in classes 30 and 40+, and in the 20 %
     combinations that had a shortage.

    python lib/scripts/pairs2m_tables.py --gen DIR --out lib/cache/pairs2m [--recount 2000]
"""

import argparse
import hashlib
import json
import platform
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SHORT = {"p": "proton", "pi": "pion", "e": "electron"}
SETS = ("train", "val", "test")


def species_of(name):
    for a in ("pi", "p", "e"):
        if name.startswith(a) and name[len(a):] in SHORT:
            return SHORT[a], SHORT[name[len(a):]]
    raise ValueError(name)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def int_type(v):
    m = int(np.max(v)) if len(v) else 0
    if np.min(v) < 0:
        raise ValueError("negative count")
    return (pa.int16(), np.int16) if m <= np.iinfo(np.int16).max else (pa.int32(), np.int32)


def write_table(table, folder, manifest, dict_cols, plain_cols):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "part-00000.parquet"
    with pq.ParquetWriter(path, table.schema, compression="zstd", compression_level=9, use_dictionary=dict_cols,
                          column_encoding={c: "PLAIN" for c in plain_cols}, write_statistics=True) as w:
        w.write_table(table, row_group_size=1 << 20)
    meta = pq.ParquetFile(path).metadata
    enc = {meta.schema.column(j).name: sorted(set(meta.row_group(0).column(j).encodings)) for j in range(meta.num_columns)}
    manifest["schema"] = [dict(name=f.name, type=str(f.type), encodings=enc.get(f.name)) for f in table.schema]
    manifest["parts"] = [dict(file=path.name, rows=table.num_rows, bytes=path.stat().st_size, sha256=sha256(path))]
    manifest["compression"] = "zstd level 9"
    manifest["versions"] = dict(python=platform.python_version(), numpy=np.__version__, pyarrow=pa.__version__, duckdb=duckdb.__version__)
    manifest["created"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (folder / "_manifest.json").write_text(json.dumps(manifest, indent=1))
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gen", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--recount", type=int, default=2000, help="pairs per dataset recounted from the shower tables")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--datasets", default=None, help="comma-separated subset of the datasets (tests)")
    ap.add_argument("--showers", default=None, help="folder of the shower datasets (default: --out)")
    a = ap.parse_args()
    t0 = time.time()
    gen, out = Path(a.gen), Path(a.out)
    datasets = sorted(p.name for p in gen.iterdir() if (p / "pairs.csv").exists())
    if a.datasets:
        datasets = [d for d in datasets if d in a.datasets.split(",")]
    checks = dict(datasets={}, species={})
    split_of = {}
    # ---- events tables
    for f in sorted(gen.glob("events_*.csv")):
        sp = f.stem.split("_", 1)[1]
        ev = pd.read_csv(f)
        if ev.event_number.duplicated().any():
            raise ValueError(f"{f}: a shower twice")
        # check 3: exact quotas per bin
        n = ev.groupby("bin").size()
        got = ev.groupby(["bin", "split"]).size().unstack(fill_value=0)
        q = np.floor(0.15 * n.to_numpy() + 0.5).astype(int)          # std::lround, as the generator
        bad = int(((got["val"] != q) | (got["test"] != q) | (got["train"] != n.to_numpy() - 2 * q)).sum())
        tab = pa.table({"event_number": pa.array(ev.event_number.to_numpy(np.int32), pa.int32()),
                        "split": pa.array(ev.split.to_numpy(), pa.string()).dictionary_encode()})
        write_table(tab, out / f"events_{sp}", dict(
            dataset=f"events_{sp}", kind="the set (train / val / test) of every shower of the species, shared by all pair datasets",
            rows=len(ev), sort_key=["event_number"], per_split={s: int((ev.split == s).sum()) for s in SETS},
            quota_rule="per momentum bin of n showers: val = test = round(0.15 n), train = the rest"), ["split"], ["event_number"])
        split_of[sp] = pd.Series(ev.split.to_numpy(), index=ev.event_number.to_numpy())
        checks["species"][sp] = dict(showers=len(ev), bins=int(len(n)), bins_with_wrong_quota=bad)
        print(f"[{time.time() - t0:6.0f} s] events {sp}: {len(ev):,} showers, bins with a wrong quota: {bad}", flush=True)
    con = duckdb.connect()
    con.execute("SET threads TO 32")
    for name in datasets:
        sa, sb = species_of(name)
        d = gen / name
        p = pd.read_csv(d / "pairs.csv")
        alloc = pd.read_csv(d / "allocation.csv")
        summ = json.loads((d / "summary.json").read_text())
        c = {}
        # check 1: per (set, combination, class) against the targets (0/10/20) and the class totals of the summary
        same = sa == sb
        lo, hi = (np.minimum(p.bin_a, p.bin_b), np.maximum(p.bin_a, p.bin_b)) if same else (p.bin_a, p.bin_b)
        cnt = p.assign(i=lo, j=hi).groupby(["split", "i", "j", "overlap"]).size()
        al = alloc.set_index(["split", "bin_a", "bin_b", "overlap"])
        sel = cnt.reindex(al.index, fill_value=0)
        c["cells_selected_mismatch"] = int((sel.to_numpy() != al.selected.to_numpy()).sum())
        tgt = al.target.to_numpy()
        m = al.index.get_level_values("overlap").to_numpy() <= 20
        c["common_target_mismatch"] = int((sel.to_numpy()[m] != tgt[m]).sum())
        c["pairs"] = len(p)
        c["per_class_split"] = {str(k): {s: int(((p.overlap == k) & (p.split == s)).sum()) for s in SETS} for k in (0, 10, 20, 30, 40)}
        c["summary_mismatch"] = int(sum(c["per_class_split"][str(10 * k)][s] != summ["classes"][str(10 * k)]["selected"][i]
                                        for k in range(5) for i, s in enumerate(SETS)))
        # check 2: both showers in the pair's set (events tables)
        c["pairs_across_sets"] = int((split_of[sa].reindex(p.event_a).to_numpy() != p.split.to_numpy()).sum()
                                     + (split_of[sb].reindex(p.event_b).to_numpy() != p.split.to_numpy()).sum())
        # check 4: repeated pairs
        ea64, eb64 = p.event_a.to_numpy(np.int64), p.event_b.to_numpy(np.int64)
        key = (np.minimum(ea64, eb64) << 24) + np.maximum(ea64, eb64) if same else (ea64 << 24) + eb64
        c["repeated_pairs"] = int(pd.Series(key).duplicated().sum())
        c["a_equals_b"] = int((p.event_a == p.event_b).sum()) if same else 0
        # check 6: uses per shower
        def uses(df):
            u = pd.concat([df.event_a.rename("e").to_frame().assign(s=sa), df.event_b.rename("e").to_frame().assign(s=sb)]).groupby(["s", "e"]).size()
            h = np.bincount(u.to_numpy())
            return dict(showers=int(len(u)), max=int(u.max()) if len(u) else 0, mean=float(u.mean()) if len(u) else 0.0,
                        histogram=h.tolist())
        short20 = al[(al.index.get_level_values("overlap") == 20) & (al.available_in_split < summ["q_per_split"][0])]
        corner = p[(p.overlap == 20) & pd.MultiIndex.from_arrays([p.split, lo, hi]).isin(
            short20.index.droplevel("overlap").unique())] if len(short20) else p.iloc[:0]
        c["uses"] = dict(all=uses(p), class30=uses(p[p.overlap == 30]), class40=uses(p[p.overlap == 40]), short20=uses(corner))
        # check 5: recount from the shower tables (cellID)
        rs = p.sample(min(a.recount, len(p)), random_state=a.seed)
        con.register("rs", rs[["pair", "event_a", "event_b", "cells_a", "cells_b", "shared"]])
        shw = Path(a.showers) if a.showers else out
        src_a, src_b = shw / f"{sa}_showers_2m" / "part-*.parquet", shw / f"{sb}_showers_2m" / "part-*.parquet"
        r = con.execute(f"""
            WITH a AS (SELECT rs.pair, s.x, s.y, s.z FROM rs JOIN read_parquet('{src_a}') s ON s.event_number = rs.event_a),
                 b AS (SELECT rs.pair, s.x, s.y, s.z FROM rs JOIN read_parquet('{src_b}') s ON s.event_number = rs.event_b),
                 na AS (SELECT pair, count(*) n FROM a GROUP BY pair), nb AS (SELECT pair, count(*) n FROM b GROUP BY pair),
                 i AS (SELECT a.pair, count(*) n FROM a JOIN b ON a.pair = b.pair AND a.x = b.x AND a.y = b.y AND a.z = b.z GROUP BY a.pair)
            SELECT count(*) FILTER (WHERE na.n IS DISTINCT FROM rs.cells_a) AS bad_a,
                   count(*) FILTER (WHERE nb.n IS DISTINCT FROM rs.cells_b) AS bad_b,
                   count(*) FILTER (WHERE coalesce(i.n, 0) <> rs.shared) AS bad_shared, count(*) AS n
            FROM rs LEFT JOIN na USING (pair) LEFT JOIN nb USING (pair) LEFT JOIN i USING (pair)""").fetchone()
        c["recount"] = dict(pairs=r[3], cells_a_differ=r[0], cells_b_differ=r[1], shared_differ=r[2])
        con.unregister("rs")
        # the table
        ta, na_ = int_type(np.concatenate([p.cells_a, p.cells_b, p.shared]))
        tab = pa.table({
            "pair": pa.array(p.pair.to_numpy(np.int32), pa.int32()),
            "split": pa.array(p.split.to_numpy(), pa.string()).dictionary_encode(),
            "event_a": pa.array(p.event_a.to_numpy(np.int32), pa.int32()),
            "event_b": pa.array(p.event_b.to_numpy(np.int32), pa.int32()),
            "bin_a": pa.array(p.bin_a.to_numpy(np.uint8), pa.uint8()),
            "bin_b": pa.array(p.bin_b.to_numpy(np.uint8), pa.uint8()),
            "cells_a": pa.array(p.cells_a.to_numpy(na_), ta),
            "cells_b": pa.array(p.cells_b.to_numpy(na_), ta),
            "shared": pa.array(p.shared.to_numpy(na_), ta),
            "overlap": pa.array(p.overlap.to_numpy(np.uint8), pa.uint8()),
        })
        if not (np.diff(p.pair.to_numpy()) == 1).all():
            raise ValueError("pair ids are not 0..N-1 in order")
        folder = out / f"pairs_{name}"
        write_table(tab, folder, dict(
            dataset=f"pairs_{name}", kind="A+B shower pairs (particle issue #5); hits in the shower datasets",
            species_a=sa, species_b=sb, showers_a=f"{sa}_showers_2m", showers_b=f"{sb}_showers_2m", events_a=f"events_{sa}",
            events_b=f"events_{sb}", rows=len(p), sort_key=["pair"], overlap_classes={"0": "J = 0", "10": "0 < J <= 10 %",
            "20": "10 < J <= 20 %", "30": "20 < J <= 30 %", "40": "J > 30 %"},
            jaccard="shared / (cells_a + cells_b - shared), cells = hit cells (tower x layer)",
            bins="floor(momentum / (GeV/c)), 0..79; the issue's bin i = bin + 1",
            generator=summ, checks=c), ["split", "bin_a", "bin_b", "overlap"], ["pair", "event_a", "event_b"])
        shutil.copy(d / "allocation.csv", folder / "allocation.csv")
        shutil.copy(d / "summary.json", folder / "summary.json")
        checks["datasets"][name] = c
        print(f"[{time.time() - t0:6.0f} s] {name}: {len(p):,} pairs; cells off target {c['common_target_mismatch']}, selected off "
              f"{c['cells_selected_mismatch']}, summary off {c['summary_mismatch']}, across sets {c['pairs_across_sets']}, repeated "
              f"{c['repeated_pairs']}, recount differs {c['recount']['cells_a_differ']}/{c['recount']['cells_b_differ']}/"
              f"{c['recount']['shared_differ']} of {c['recount']['pairs']}; uses max {c['uses']['all']['max']}", flush=True)
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    print(f"[{time.time() - t0:6.0f} s] written to {out}", flush=True)


if __name__ == "__main__":
    main()
