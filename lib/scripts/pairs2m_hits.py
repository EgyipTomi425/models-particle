"""A+B hit table of some pairs of a 2M pair set (particle issue #5) in the dashboard's layout (particle issue #4).

The pairs (pairs_<dataset>) and the single-shower hits (<species>_showers_2m) are joined with DuckDB; nothing of the
2M sets has to be stored as A+B hits. Every hit of each shower is one row with its own energy: a cell hit by both
showers is one 'A' and one 'B' row, as in the earlier export and the dashboard's cell census (no 'A+B' rows; changed
on 2026-12-08 from one summed 'A+B' row). cellID: one ID per cell position, the encoding of the events at >= 20 GeV/c
of the three 2M samples, which is one-to-one with the positions (in the samples a position carries one of two cellIDs
and an ID can stand for two positions; see pairs2m_store.py). Columns, in the order of the dashboard layout (the
model columns, the times and the per-shower frames are not part of these tables; v3_dashboard.py writes the complete
tables with the networks' outputs):
  event_number int32 (= pair), overlap int16 (the pair's class 0/10/20/30/40), cellID int64, x, y, z float32,
  energy float64, particle_origin string (A, B), incoming_momentum_A/B, incoming_theta_A/B, incoming_phi_A/B
  float32, centroid_A_x/y/z, centroid_B_x/y/z, centroid_AB_distance float32 (energy-weighted, absolute frame: A from
  its 'A' rows, B from its 'B' rows).
Rows sorted by (event_number, particle_origin, z, cellID); ZSTD 9; encodings as the guide's table.

    python lib/scripts/pairs2m_hits.py --dataset pp --split test --limit 1000 --out FILE.parquet [--root lib/cache/pairs2m]
"""

import argparse
import time
from pathlib import Path

import duckdb
import pyarrow.parquet as pq

SHORT = {"p": "proton", "pi": "pion", "e": "electron"}


def species_of(name):
    for a in ("pi", "p", "e"):
        if name.startswith(a) and name[len(a):] in SHORT:
            return SHORT[a], SHORT[name[len(a):]]
    raise ValueError(name)


def query(root, dataset, split, limit, showers=None):
    sa, sb = species_of(dataset)
    showers = showers or root
    pairs = f"read_parquet('{root}/pairs_{dataset}/part-*.parquet')"
    sh_a = f"read_parquet('{showers}/{sa}_showers_2m/part-*.parquet')"
    sh_b = f"read_parquet('{showers}/{sb}_showers_2m/part-*.parquet')"
    every = " UNION ALL ".join(f"SELECT x, y, z, cellID FROM read_parquet('{showers}/{q}_showers_2m/part-*.parquet') "
                               "WHERE incoming_momentum >= 20" for q in ("proton", "pion", "electron"))
    where = f"WHERE split = '{split}'" if split else ""
    lim = f"LIMIT {int(limit)}" if limit else ""
    return f"""
WITH p AS (SELECT pair, event_a, event_b, overlap FROM {pairs} {where} ORDER BY pair {lim}),
cm AS (SELECT x, y, z, min(cellID) AS cid FROM ({every}) GROUP BY x, y, z),
a AS (SELECT p.pair, s.* EXCLUDE (event_number) FROM p JOIN {sh_a} s ON s.event_number = p.event_a),
b AS (SELECT p.pair, s.* EXCLUDE (event_number) FROM p JOIN {sh_b} s ON s.event_number = p.event_b),
h AS (SELECT pair, x, y, z, energy, 'A' AS particle_origin FROM a UNION ALL SELECT pair, x, y, z, energy, 'B' FROM b),
hc AS (SELECT h.*, cm.cid AS cellID FROM h LEFT JOIN cm ON cm.x = h.x AND cm.y = h.y AND cm.z = h.z),
ka AS (SELECT pair, any_value(incoming_momentum) pA, any_value(incoming_theta) tA, any_value(incoming_phi) fA FROM a GROUP BY pair),
kb AS (SELECT pair, any_value(incoming_momentum) pB, any_value(incoming_theta) tB, any_value(incoming_phi) fB FROM b GROUP BY pair),
c AS (
  SELECT pair,
         sum(energy * x) FILTER (WHERE particle_origin = 'A') / sum(energy) FILTER (WHERE particle_origin = 'A') AS c_ax,
         sum(energy * y) FILTER (WHERE particle_origin = 'A') / sum(energy) FILTER (WHERE particle_origin = 'A') AS c_ay,
         sum(energy * z) FILTER (WHERE particle_origin = 'A') / sum(energy) FILTER (WHERE particle_origin = 'A') AS c_az,
         sum(energy * x) FILTER (WHERE particle_origin = 'B') / sum(energy) FILTER (WHERE particle_origin = 'B') AS c_bx,
         sum(energy * y) FILTER (WHERE particle_origin = 'B') / sum(energy) FILTER (WHERE particle_origin = 'B') AS c_by,
         sum(energy * z) FILTER (WHERE particle_origin = 'B') / sum(energy) FILTER (WHERE particle_origin = 'B') AS c_bz
  FROM h GROUP BY pair)
SELECT hc.pair::INTEGER AS event_number, p.overlap::SMALLINT AS overlap, hc.cellID, hc.x, hc.y, hc.z, hc.energy, hc.particle_origin,
       ka.pA AS incoming_momentum_A, kb.pB AS incoming_momentum_B, ka.tA AS incoming_theta_A, kb.tB AS incoming_theta_B,
       ka.fA AS incoming_phi_A, kb.fB AS incoming_phi_B,
       c.c_ax::FLOAT AS centroid_A_x, c.c_ay::FLOAT AS centroid_A_y, c.c_az::FLOAT AS centroid_A_z,
       c.c_bx::FLOAT AS centroid_B_x, c.c_by::FLOAT AS centroid_B_y, c.c_bz::FLOAT AS centroid_B_z,
       sqrt((c.c_ax - c.c_bx) ^ 2 + (c.c_ay - c.c_by) ^ 2 + (c.c_az - c.c_bz) ^ 2)::FLOAT AS centroid_AB_distance
FROM hc JOIN p USING (pair) JOIN ka USING (pair) JOIN kb USING (pair) JOIN c USING (pair)
ORDER BY event_number, particle_origin, z, cellID"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--root", default="lib/cache/pairs2m")
    ap.add_argument("--showers", default=None, help="folder of the shower tables (default: --root)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    con = duckdb.connect()
    t = con.execute(query(a.root, a.dataset, a.split, a.limit, a.showers)).to_arrow_table()
    if t.column("cellID").null_count:
        raise SystemExit(f"{t.column('cellID').null_count} hits on a position never hit at >= 20 GeV/c")
    dict_cols = ["overlap", "particle_origin", "x", "y", "z", "incoming_momentum_A", "incoming_momentum_B", "incoming_theta_A",
                 "incoming_theta_B", "incoming_phi_A", "incoming_phi_B"]
    with pq.ParquetWriter(a.out, t.schema, compression="zstd", compression_level=9, use_dictionary=dict_cols,
                          column_encoding={"event_number": "PLAIN", "cellID": "PLAIN", "energy": "BYTE_STREAM_SPLIT"}) as w:
        w.write_table(t, row_group_size=1 << 20)
    n_ev = len(set(t.column("event_number").to_pylist()))
    print(f"{t.num_rows:,} hits of {n_ev:,} pairs -> {a.out} ({Path(a.out).stat().st_size / t.num_rows:.1f} bytes/hit, "
          f"{time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
