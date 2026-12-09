"""Single-particle showers of the 2M-event balanced 0-80 GeV/c samples as Parquet, in the layout of the dashboard's hit
tables (Martin's pack_hits.py guide, particle issue #4). The pair generator's inputs are made from these tables by
pairs2m_store.py.

One dataset per particle; one row per hit cell of a single shower (the CSV rows, every cell occurs once per event):
    event_number int32, cellID int64, x, y, z float32 (mm), energy float64 (GeV),
    incoming_momentum float32 (GeV/c), incoming_theta, incoming_phi float32 (rad)
As in the guide's 67-column layout of the A+B hit tables:
- rows sorted by (event_number, z, cellID); float32 for the float columns except energy (float64); -0.0 stored as
  +0.0; no NaN or infinite value is accepted;
- not stored: x/y/z_local and x/y/z_trans (the dashboard rebuilds the per-shower frames from the absolute
  coordinates), incoming_momentum_bin if it equals the floor of the stored float32 momentum for every event (otherwise
  it is kept, as uint8) and earliest_contribution_time (project decision of 2026-11-29). The per-hit truth
  columns particle_type, is_secondary, parent_type and daughter_type are not in the dashboard's schema; they stay in
  the CSV;
- dictionary encoding for x, y, z and the per-shower values, PLAIN for event_number and cellID, BYTE_STREAM_SPLIT for
  energy; ZSTD level 9; row groups of 1 048 576 rows; shards of whole events (about --shard-rows rows each);
  _manifest.json with the schema, encodings, sort key, row and event counts, event range, bytes and SHA-256 per shard,
  and the source file.
    python lib/scripts/pack_showers.py --particle proton --out lib/cache/pairs2m [--workers 64]
           [--limit-bytes N]
Output: <out>/<particle>_showers_2m/part-NNNNN.parquet and _manifest.json
"""

import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")    # must be set before numpy is imported (see readout_single_cells)

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.csv as pv  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE.parent))

from readout_single_cells import FILES, ranges  # noqa: E402

FLOATS = ("x", "y", "z", "energy", "incoming_momentum", "incoming_theta", "incoming_phi")
READ = ("event_number", "cellID") + FLOATS + ("incoming_momentum_bin",)
BLOCK = 1 << 28
ROW_GROUP = 1 << 20
Z_FIRST, PITCH = 3662.4, 20.5
D = {}                        # the concatenated columns, inherited by the forked shard writers


def log(t0, msg):
    print(f"[{time.time() - t0:7.0f} s] {msg}", flush=True)


def parse_range(args):
    """Rows of one byte range, saved as one .npz in the work folder; returns (index, rows)."""
    i, path, start, end, header, work = args
    conv = pv.ConvertOptions(include_columns=list(READ), column_types={
        "event_number": pa.int64(), "cellID": pa.int64(), "incoming_momentum_bin": pa.int64(), **{c: pa.float64() for c in FLOATS}})
    ro = pv.ReadOptions(use_threads=False, block_size=BLOCK + len(header) + (1 << 20))
    parts = {c: [] for c in READ}
    pos, rest = start, b""
    with open(path, "rb") as fh:
        fh.seek(start)
        while pos < end or rest:
            chunk = fh.read(min(BLOCK, end - pos)) if pos < end else b""
            pos += len(chunk)
            buf = rest + chunk
            if pos < end:
                cut = buf.rfind(b"\n") + 1
                buf, rest = buf[:cut], buf[cut:]
            else:
                rest = b""
            if not buf:
                continue
            t = pv.read_csv(pa.py_buffer(header + buf), read_options=ro, convert_options=conv)
            for c in READ:
                parts[c].append(t.column(c).to_numpy())
    col = {c: np.concatenate(parts[c]) if parts[c] else np.zeros(0) for c in READ}
    ev = col["event_number"]
    if len(ev) and (ev.min() < 0 or ev.max() >= 2 ** 31):
        raise ValueError("event_number does not fit int32")
    for c in FLOATS:
        if not np.all(np.isfinite(col[c])):
            raise ValueError(f"{c}: NaN or infinite value")
    kf = (col["z"] - Z_FIRST) / PITCH
    k = np.rint(kf).astype(np.int64)
    if len(k) and (np.abs(kf - k).max() > 1e-3 or k.min() < 0 or k.max() > 59):
        raise ValueError("a hit is not on one of the 60 layers")
    out = Path(work) / f"range_{i:04d}.npz"
    np.savez(out, ev=ev.astype(np.int32), cid=col["cellID"].astype(np.int64), x=col["x"].astype(np.float32),
             y=col["y"].astype(np.float32), z=col["z"].astype(np.float32), e=col["energy"].astype(np.float64),
             p=col["incoming_momentum"], t=col["incoming_theta"], f=col["incoming_phi"],
             b=col["incoming_momentum_bin"].astype(np.int16), k=k.astype(np.int8))
    return i, len(ev)


def shard_rows(blocks):
    """Row indices of the given event blocks (in that order), and the local event index of every row."""
    s, e = D["bstart"][blocks], D["bend"][blocks]
    n = e - s
    rows = np.repeat(s, n) + (np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n))
    return rows, np.repeat(np.arange(len(blocks), dtype=np.int64), n), n


def write_shard(args):
    """One part file of whole events, rows sorted by (event_number, z, cellID)."""
    i, blocks, path, work, with_bin = args
    rows, local, n = shard_rows(blocks)
    order = np.argsort((local.astype(np.uint64) << np.uint64(40)) | (D["k"][rows].astype(np.uint64) << np.uint64(34))
                       | D["cid"][rows].astype(np.uint64), kind="stable")
    r = rows[order]
    loc = local[order]
    fix = lambda v: np.where(v == 0, np.zeros(1, v.dtype), v)  # noqa: E731   -0.0 -> +0.0
    cols = {"event_number": pa.array(D["ev"][r], pa.int32()), "cellID": pa.array(D["cid"][r], pa.int64()),
            "x": pa.array(fix(D["x"][r]), pa.float32()), "y": pa.array(fix(D["y"][r]), pa.float32()),
            "z": pa.array(fix(D["z"][r]), pa.float32()), "energy": pa.array(fix(D["e"][r]), pa.float64()),
            "incoming_momentum": pa.array(fix(D["ev_p32"][blocks][loc]), pa.float32()),
            "incoming_theta": pa.array(fix(D["ev_t32"][blocks][loc]), pa.float32()),
            "incoming_phi": pa.array(fix(D["ev_f32"][blocks][loc]), pa.float32())}
    if with_bin:
        cols["incoming_momentum_bin"] = pa.array(D["ev_b"][blocks][loc].astype(np.uint8), pa.uint8())
    table = pa.table(cols)
    dict_cols = ["x", "y", "z", "incoming_momentum", "incoming_theta", "incoming_phi"] + (["incoming_momentum_bin"] if with_bin else [])
    with pq.ParquetWriter(path, table.schema, compression="zstd", compression_level=9, use_dictionary=dict_cols,
                          column_encoding={"event_number": "PLAIN", "cellID": "PLAIN", "energy": "BYTE_STREAM_SPLIT"},
                          write_statistics=True,
                          sorting_columns=[pq.SortingColumn(0), pq.SortingColumn(table.schema.get_field_index("z")),
                                           pq.SortingColumn(1)]) as w:
        w.write_table(table, row_group_size=ROW_GROUP)
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    ev = D["ev"][r]
    return dict(file=Path(path).name, rows=int(len(r)), events=int(len(blocks)), first_event=int(ev[0]), last_event=int(ev[-1]),
                bytes=os.path.getsize(path), sha256=h.hexdigest())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--particle", choices=tuple(FILES), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--shard-rows", type=int, default=650_000_000, help="about 10 GB per part at the measured ~15 bytes/row")
    ap.add_argument("--limit-bytes", type=int, default=None, help="read only the first N bytes of the CSV (tests)")
    ap.add_argument("--work", default=None, help="folder for the temporary range files (default <out>/_work_<particle>)")
    a = ap.parse_args()
    t0 = time.time()
    src = Path(FILES[a.particle])
    name = f"{a.particle}_showers_2m" + ("_test" if a.limit_bytes else "")
    out = Path(a.out) / name
    work = Path(a.work) if a.work else Path(a.out) / f"_work_{a.particle}"
    if out.exists():
        raise SystemExit(f"{out} exists; remove it first")
    out.mkdir(parents=True)
    work.mkdir(parents=True, exist_ok=True)
    header, rng = ranges(str(src), a.workers)
    if a.limit_bytes:
        rng = [(s, min(e, a.limit_bytes)) for s, e in rng if s < a.limit_bytes]
        # the last range must end at a line start: cut it at the last newline before the limit
        with open(src, "rb") as fh:
            s, e = rng[-1]
            fh.seek(s)
            buf = fh.read(e - s)
        rng[-1] = (s, s + buf.rfind(b"\n") + 1)
    jobs = [(i, str(src), s, e, header, str(work)) for i, (s, e) in enumerate(rng)]
    log(t0, f"{a.particle}: {len(jobs)} byte ranges of {src.name} ({os.path.getsize(src) / 1e9:.0f} GB)")
    with get_context("fork").Pool(len(jobs)) as pool:
        res = sorted(pool.map(parse_range, jobs, chunksize=1))
    n_read = sum(n for _, n in res)
    log(t0, f"{n_read:,} rows parsed")
    files = [np.load(work / f"range_{i:04d}.npz") for i, _ in res]
    for c in ("ev", "cid", "x", "y", "z", "e", "p", "t", "f", "b", "k"):
        D[c] = np.concatenate([f[c] for f in files])
    del files
    for i, _ in res:
        (work / f"range_{i:04d}.npz").unlink()
    ev = D["ev"]
    starts = np.flatnonzero(np.concatenate([[True], ev[1:] != ev[:-1]]))
    D["bstart"], D["bend"] = starts, np.append(starts[1:], len(ev))
    bev = ev[starts]
    if len(np.unique(bev)) != len(bev):
        raise ValueError("the rows of an event are not contiguous in the CSV")
    # per-event values: constant within the event
    for c in ("p", "t", "f", "b"):
        first = D[c][starts]
        if not np.array_equal(D[c], np.repeat(first, D["bend"] - starts)):
            raise ValueError(f"{c} varies within an event")
        D["ev_" + c] = first
    D["ev_p32"], D["ev_t32"], D["ev_f32"] = (D["ev_" + c].astype(np.float32) for c in ("p", "t", "f"))
    # the dropped bin column must follow from the stored float32 momentum
    bin_from_32 = np.minimum(np.floor(D["ev_p32"].astype(np.float64)), 79).astype(np.int64)
    bin_bad = int((bin_from_32 != D["ev_b"]).sum())
    bin_bad64 = int((np.minimum(np.floor(D["ev_p"]), 79).astype(np.int64) != D["ev_b"]).sum())
    with_bin = bin_bad > 0
    log(t0, f"{len(bev):,} events; momentum bin rule (floor of float32 / float64 momentum) broken by {bin_bad} / {bin_bad64} "
            f"events -> bin column {'stored' if with_bin else 'not stored'}")
    order = np.argsort(bev, kind="stable")            # events in ascending event_number
    nrow = (D["bend"] - starts)[order]
    cut = np.searchsorted(np.cumsum(nrow), np.arange(a.shard_rows, nrow.sum(), a.shard_rows), side="left")
    groups = np.split(order, cut + 1) if len(cut) else [order]
    groups = [g for g in groups if len(g)]
    jobs = [(i, g, str(out / f"part-{i:05d}.parquet"), str(work), with_bin) for i, g in enumerate(groups)]
    log(t0, f"writing {len(jobs)} part files")
    with get_context("fork").Pool(min(len(jobs), 32)) as pool:
        parts = pool.map(write_shard, jobs, chunksize=1)
    n_rows = sum(p["rows"] for p in parts)
    if n_rows != n_read or sum(p["events"] for p in parts) != len(bev):
        raise ValueError("rows or events lost while writing")
    for i in range(1, len(parts)):
        if parts[i]["first_event"] <= parts[i - 1]["last_event"]:
            raise ValueError("part files are not in ascending event order")
    schema = pq.read_schema(out / parts[0]["file"])
    meta = pq.ParquetFile(out / parts[0]["file"]).metadata
    enc = {meta.schema.column(j).name: sorted(set(meta.row_group(0).column(j).encodings)) for j in range(meta.num_columns)}
    manifest = dict(
        dataset=name, kind="single-particle showers (one row per hit cell)", particle=a.particle,
        schema=[dict(name=f.name, type=str(f.type), encodings=enc.get(f.name)) for f in schema],
        sort_key=["event_number", "z", "cellID"], compression="zstd level 9", row_group_rows=ROW_GROUP,
        zero_rule="-0.0 stored as +0.0", nan_rule="no NaN or infinite values (the run stops otherwise)",
        not_stored={"x_local, y_local, z_local, x_trans, y_trans, z_trans": "per-shower frames, rebuilt by the dashboard from x, y, z",
                    **({} if with_bin else {"incoming_momentum_bin": "floor of the stored float32 momentum (checked for every event)"}),
                    "earliest_contribution_time": "project decision of 2026-11-29",
                    "particle_type, is_secondary, parent_type, daughter_type": "per-hit truth not in the dashboard's schema; kept in the CSV"},
        **({"stored_although_derivable": {"incoming_momentum_bin": f"floor of the stored float32 momentum differs from the CSV bin for "
                                          f"{bin_bad} events (float32 rounding at a bin edge), so the CSV's bin is kept (uint8, dictionary)"}}
           if with_bin else {}),
        rows=n_rows, events=int(len(bev)), event_range=[int(bev.min()), int(bev.max())], parts=parts,
        source=dict(file=str(src), bytes=os.path.getsize(src), bytes_read=int(rng[-1][1]), rows=n_read, events=int(len(bev))),
        momentum_bin_rule_broken=dict(float32=bin_bad, float64=bin_bad64),
        versions=dict(python=platform.python_version(), numpy=np.__version__, pyarrow=pa.__version__),
        created=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    (out / "_manifest.json").write_text(json.dumps(manifest, indent=1))
    log(t0, f"{n_rows:,} rows, {len(bev):,} events, {sum(p['bytes'] for p in parts) / 1e9:.2f} GB "
            f"({sum(p['bytes'] for p in parts) / n_rows:.2f} bytes/row) -> {out}")
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
