"""Dashboard tables of the v3 networks (particle issue #4) on the test pairs of the 2M pair sets (particle issue #5).

One table per species and readout, in the packaged hits_all_models layout of issue #4 (Martin's guide, schema version
2) without the two contribution times (project decision of 2026-11-29): 67 columns, rows sorted by (event_number,
particle_origin, z, cellID), float32 except energy (float64), the guide's encodings, ZSTD level 9, row groups of
1,048,576 rows, parts of whole events, and the guide's _manifest.json. Output: lib/cache/dashboard_v3/v3_<species>_<ro>/.

Rows
- One row per hit of each shower of a pair: the hits of the 2M single-shower tables (pack_showers.py).
- event_number is the pair; overlap is the pair's class (issue #5: 0, 10, 20, 30 and 40, where 40 stands for 40+ %).
- A cell hit by both showers is one 'A' row and one 'B' row, each with its own shower's energy. The earlier export (the
  data the dashboard was built on) stores shared cells this way, and the dashboard's cell census counts them as split.
  There are no 'A+B' rows.
- cellID is one ID per cell position: the encoding of the events at >= 20 GeV/c of the three 2M samples, which is
  one-to-one with the positions. In the 2M samples a position carries one of two cellIDs, and an ID can stand for two positions (see
  pairs2m_store.py).
- The momentum bins, the four local/trans truths of angle and energy, the six frame coordinates and the 18 *_energy maps
  are not carried, as the guide says. The bins equal floor(momentum) at float32 for every shower of these pairs.

Networks
- The v3 x-y networks of the readout (lib/cache/v3/<species>/{seg,energy,angle}_<ro>.pt). They were trained in absolute
  coordinates only, so only the *_absolute_* columns hold outputs.
- The local and trans network columns are 0: the dashboard's ingest accepts no NULL there. The manifest says so.

Column definitions
- segmentation_absolute_pred: the network's A share of the hit's readout cell (tower x channel) in the merged event.
  A and B are oriented per pair as in the metrics: the orientation with the smaller energy-weighted error.
- segmentation_absolute_true: the true A share of the hit's 60-layer cell, E_A / (E_A + E_B). So the energy-weighted
  |pred - true| over a pair's rows is the pair's MAE_w60.
- energy_absolute_pred / _true: the predicted and true momentum (GeV/c) of the row's shower.
- angle_absolute_pred / _true: the same for the polar angle (rad).
- The energy and angle predictions are those of the final scoring (readout/results/v3/<species>/<task>_<ro>_test.npz).
- *_gradcam: |gradient x activation|, summed over the features of the token features.
  - The features: for seg, the input of the slot attention; for energy and angle, the output of the x-y blocks.
  - The gradient: for seg, of the energy-weighted split decisiveness (the old segmentation model's target); for energy
    and angle, of the output (log p, theta).
  - Divided by its maximum per pair (seg) or per shower: [0, 1].
- *_shapcam: the Shapley values of v3_shapcam.py, divided by the largest |value| per pair or shower: [-1, 1].
  - seg: the tokens are the players; exact, with the slots fixed.
  - energy and angle: the channels are the players; exact (all 2^C coalitions) for ePIC 7 and, with --exact, hw#1;
    32 antithetic orders for 60 layers (`sampling` compares sampled and exact values on test showers). A channel's value
    is split over its tokens by energy.
- The maps are computed on the tokens (tower x channel) at the detector's own positions. A hit takes its token's value,
  with no resampling. Both maps are rounded to 6 decimals.

Checks (the run stops otherwise)
- The canonical cellIDs are one-to-one, and every hit has one.
- Every hit is on the lattice and the 60 layers. The hits of every shower equal the network's input cells: same cells,
  same float32 energies.
- Every hit finds its token.
- The seg metrics recomputed here equal the final scoring's, pair by pair.
- The networks' outputs here agree with the final scoring's (the stored predictions are the final scoring's).
- The Shapley values add up to f(all) - f(none).

    python lib/scripts/v3_dashboard.py export --species proton --readout 60 [--limit N] [--out DIR]
    python lib/scripts/v3_dashboard.py verify --species proton --readout 60 [--out DIR]
    python lib/scripts/v3_dashboard.py sampling --species proton --readout hw1 [--limit 1000]
    python lib/scripts/v3_dashboard.py spotcheck --species proton --readout 60 [--limit 32]
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import duckdb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE.parent))

import v3_shapcam as vs  # noqa: E402
import v3_train as v  # noqa: E402

from lib.readout import towers  # noqa: E402
from lib.readout import train as tr  # noqa: E402

OUT = v.LIB / "cache" / "dashboard_v3"
L = towers.LATTICE
Z_FIRST, PITCH = 3662.4, 20.5
ROW_GROUP_ROWS = 1 << 20
ROWS_PER_PART = 430_000_000          # about 10 GB at the estimated 23 B/row
SEG_BATCH = 64                       # as v3_train.eval_seg: the same batches give the same per-pair results
REG_BATCH = {60: 64}                 # showers per batch of the regression maps; 512 for <= 13 channels
TOOL_VERSION = "1.0"

# ------------------------------------------------------------------------------------------------------ the layout --
MODELS, FRAMES = ("angle", "energy", "segmentation"), ("absolute", "local", "trans")
FIELDS = ("pred", "true", "gradcam", "gradcam_energy", "shapcam", "shapcam_energy")


def input_columns():
    """The 99 columns of hits_all_models (schema version 1), in file order (calosrv db/ddl.py, the guide's script)."""
    cols = ["event_number", "overlap", "cellID"]
    for suffix in ("", "_local", "_trans"):
        cols += [f"{a}{suffix}" for a in "xyz"]
    cols += ["energy", "particle_origin", "earliest_contribution_time_A", "earliest_contribution_time_B",
             "incoming_momentum_A", "incoming_momentum_B", "incoming_momentum_bin_A", "incoming_momentum_bin_B",
             "incoming_theta_A", "incoming_theta_B", "incoming_phi_A", "incoming_phi_B"]
    for suffix in ("", "_trans", "_local"):
        for shower in "AB":
            cols += [f"centroid_{shower}_{a}{suffix}" for a in "xyz"]
        cols.append(f"centroid_AB_distance{suffix}")
    for m in MODELS:
        for f in FRAMES:
            cols += [f"{m}_{f}_{k}" for k in FIELDS]
    return cols


INPUT = input_columns()
assert len(INPUT) == 99
DERIVED = {
    "angle_local_true": "angle_absolute_true", "angle_trans_true": "angle_absolute_true",
    "energy_local_true": "energy_absolute_true", "energy_trans_true": "energy_absolute_true",
    "incoming_momentum_bin_A": "floor(incoming_momentum_A)", "incoming_momentum_bin_B": "floor(incoming_momentum_B)",
}
NOT_CARRIED = [c for c in INPUT if c.endswith("_gradcam_energy") or c.endswith("_shapcam_energy")]
NOT_CARRIED_REASON = ("project decision 2026-11-28: not read by the dashboard, which computes its energy-weighted "
                      "channels from the raw maps and the hit energy; not rebuildable from the kept columns")
TIMES = ["earliest_contribution_time_A", "earliest_contribution_time_B"]
TIMES_REASON = ("project decision 2026-11-29 (team chat): the contribution times are not used; the 2M single-shower "
                "tables do not carry them")
FRAME_COLUMNS = ("x_trans", "y_trans", "z_trans", "x_local", "y_local", "z_local")
REBUILD_RULE = ("P0 = energy-weighted (x, y) centroid of the shower's first populated layer, at that layer's z; 'A+B' rows "
                "count for both showers and sit at the origin; trans = (x, y, z) - P0 of the row's shower; "
                "local = R(theta, phi) applied to trans, calosrv's verify.py convention")
COLUMNS = [c for c in INPUT if c not in DERIVED and c not in NOT_CARRIED and c not in FRAME_COLUMNS and c not in TIMES]
assert len(COLUMNS) == 67
SORT_KEY = ("event_number", "particle_origin", "z", "cellID")
ARROW_TYPE = {"event_number": pa.int32(), "overlap": pa.int16(), "cellID": pa.int64(), "particle_origin": pa.string(),
              "energy": pa.float64()}
SCHEMA = pa.schema([pa.field(c, ARROW_TYPE.get(c, pa.float32()), nullable=True) for c in COLUMNS])
#: The guide's measured best encoding per column ("dict", "plain", "bss"); floats not listed: PLAIN; others: dictionary.
ENCODING = {
    "x": "dict", "y": "plain", "z": "dict", "x_local": "bss", "y_local": "plain", "z_local": "bss",
    "x_trans": "plain", "y_trans": "plain", "z_trans": "dict", "energy": "bss",
    "earliest_contribution_time_A": "bss", "earliest_contribution_time_B": "bss",
    "event_number": "plain", "cellID": "plain", "overlap": "dict",
    "angle_local_gradcam": "dict", "angle_local_gradcam_energy": "dict", "angle_local_shapcam_energy": "dict",
    "angle_trans_gradcam_energy": "dict", "angle_trans_shapcam_energy": "dict",
    "energy_local_gradcam_energy": "dict", "energy_local_shapcam": "dict", "energy_local_shapcam_energy": "dict",
    "energy_trans_gradcam_energy": "dict", "energy_trans_shapcam": "dict", "energy_trans_shapcam_energy": "dict",
    "segmentation_local_gradcam": "dict", "segmentation_local_gradcam_energy": "dict",
    "segmentation_local_shapcam": "dict", "segmentation_local_shapcam_energy": "dict",
    "segmentation_trans_gradcam": "dict", "segmentation_trans_shapcam": "dict",
}
FLOATS = [c for c in COLUMNS if c not in ("event_number", "overlap", "cellID", "particle_origin")]
ZERO_COLUMNS = [c for c in COLUMNS if any(c.startswith(f"{m}_{f}_") for m in MODELS for f in ("local", "trans"))]
assert len(ZERO_COLUMNS) == 20


def encoding_of(col):
    return ENCODING.get(col, "plain" if col in FLOATS else "dict")


def writer_options():
    dict_cols, colenc = [], {}
    for f in SCHEMA:
        enc = encoding_of(f.name)
        if enc == "dict":
            dict_cols.append(f.name)
        else:
            if enc == "bss" and not pa.types.is_floating(f.type):
                raise SystemExit(f"BYTE_STREAM_SPLIT on the non-float column {f.name}")
            colenc[f.name] = {"plain": "PLAIN", "bss": "BYTE_STREAM_SPLIT"}[enc]
    return dict(compression="zstd", compression_level=9, use_dictionary=dict_cols, column_encoding=colenc,
                write_statistics=True, version="2.6")


def log(t0, msg):
    print(f"[{time.strftime('%H:%M:%S')} {time.time() - t0:7.0f} s] {msg}", flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(16 << 20):
            h.update(chunk)
    return h.hexdigest()


def shower_src(sp):
    return f"read_parquet('{v.PAIRS / f'{sp}_showers_2m'}/part-*.parquet')"


# ------------------------------------------------------------------------------------------------------------ hits --
def load_hits(con, sp, events, t0):
    """The hits of the showers `events` (ascending event numbers) with canonical cellIDs and lattice indices.
    Returns arrays sorted by (event, z, raw cellID) and per-event start and count."""
    src = shower_src(sp)
    every = " UNION ALL ".join(f"SELECT x, y, z, cellID FROM {shower_src(q)} WHERE incoming_momentum >= 20" for q in v.PAIR_SET)
    con.execute(f"""CREATE OR REPLACE TEMP TABLE cmap AS
        SELECT x, y, z, min(cellID) AS cid, count(DISTINCT cellID) AS n FROM ({every}) GROUP BY x, y, z""")
    n_pos, bad_pos = con.execute("SELECT count(*), count(*) FILTER (WHERE n > 1) FROM cmap").fetchone()
    bad_id = con.execute("SELECT count(*) FROM (SELECT cid FROM cmap GROUP BY cid HAVING count(*) > 1)").fetchone()[0]
    if bad_pos or bad_id:
        raise SystemExit(f"the cellIDs at >= 20 GeV/c are not one-to-one ({bad_pos} positions, {bad_id} IDs)")
    log(t0, f"canonical cellIDs of {n_pos:,} positions (events at >= 20 GeV/c of the three 2M samples), one-to-one")
    con.register("need_df", pd.DataFrame({"ev": events.astype(np.int32)}))
    t = con.execute(f"""SELECT s.event_number, s.cellID AS raw, c.cid AS cellID, s.x, s.y, s.z, s.energy
        FROM {src} s LEFT JOIN cmap c ON c.x = s.x AND c.y = s.y AND c.z = s.z
        WHERE s.event_number IN (SELECT ev FROM need_df)
        ORDER BY s.event_number, s.z, s.cellID""").arrow()
    t = t.read_all() if hasattr(t, "read_all") else t          # DuckDB >= 1.5 returns a RecordBatchReader
    con.unregister("need_df")
    if t.column("cellID").null_count:
        raise SystemExit(f"{sp}: {t.column('cellID').null_count} hits on a position never hit at >= 20 GeV/c")
    h = {c: t.column(c).to_numpy() for c in ("event_number", "raw", "cellID", "x", "y", "z", "energy")}
    del t
    ev = h["event_number"]
    start = np.searchsorted(ev, events, "left")
    stop = np.searchsorted(ev, events, "right")
    if np.any(stop == start):
        raise SystemExit(f"{sp}: a shower without hits")
    h["start"], h["count"] = start.astype(np.int64), (stop - start).astype(np.int64)
    lat = np.load(v.LIB / "cache" / f"readout_lattice_{sp}.npz")
    ref = np.load(v.LIB / "cache" / f"readout_single_{sp}_k0.2.npz")
    x, y = h["x"].astype(np.float64), h["y"].astype(np.float64)
    ix = towers.to_index(x, lat["xs"], lat["cl"]).astype(np.int64)
    iy = towers.to_index(y, lat["ys"], np.arange(len(lat["ys"]))).astype(np.int64)
    pos = ref["pos"].astype(np.float64)
    off = max(np.abs(pos[0][ix, iy] - x).max(), np.abs(pos[1][ix, iy] - y).max())
    kf = (h["z"].astype(np.float64) - Z_FIRST) / PITCH
    k = np.rint(kf).astype(np.int64)
    if off > 0.01 or np.abs(kf - k).max() > 1e-3 or k.min() < 0 or k.max() > 59 or not (ref["exists"] > 0)[ix, iy].all():
        raise SystemExit(f"{sp}: a hit off the lattice or the 60 layers")
    h["ix"], h["iy"], h["k"] = ix.astype(np.int16), iy.astype(np.int16), k.astype(np.int8)
    log(t0, f"{sp}: {len(ev):,} hits of {len(events):,} showers")
    return h


def check_against_cache(sp, h, shower_idx, t0):
    """The hits of every shower are the network's input cells (x-y cache): same (ix, iy, k), same float32 energy."""
    d = v.DATA / sp
    ptr = np.load(d / "ptr.npy")
    cx, cy, ck, ce = (np.load(d / f"{n}.npy", mmap_mode="r") for n in ("ix", "iy", "k", "e"))
    rank = np.repeat(np.arange(len(shower_idx), dtype=np.int64), h["count"])
    key = (rank << 21) | ((h["ix"].astype(np.int64) * 128 + h["iy"]) * 64 + h["k"])
    order = np.argsort(key, kind="stable")
    cnt = ptr[shower_idx + 1] - ptr[shower_idx]
    if not np.array_equal(cnt, h["count"]):
        raise SystemExit(f"{sp}: hit counts differ from the x-y cache for {int(np.sum(cnt != h['count']))} showers")
    rows = np.concatenate([np.arange(ptr[i], ptr[i + 1]) for i in shower_idx]) if len(shower_idx) < 2000 else \
        (np.repeat(ptr[shower_idx] - np.concatenate([[0], np.cumsum(cnt)[:-1]]), cnt) + np.arange(int(cnt.sum())))
    ckey = (np.repeat(np.arange(len(shower_idx), dtype=np.int64), cnt) << 21) | \
        ((np.asarray(cx[rows], np.int64) * 128 + np.asarray(cy[rows], np.int64)) * 64 + np.asarray(ck[rows], np.int64))
    if not np.array_equal(key[order], ckey):
        raise SystemExit(f"{sp}: the hits are not the x-y cache's cells")
    if not np.array_equal(h["energy"][order].astype(np.float32), np.asarray(ce[rows])):
        raise SystemExit(f"{sp}: hit energies differ from the x-y cache")
    log(t0, f"{sp}: the hits of all {len(shower_idx):,} showers equal the networks' input cells (cells and energies)")


# -------------------------------------------------------------------------------------------------------- networks --
def load_net(sp, task, ro):
    net = v.make_model(task, len(v.READOUTS[ro]))
    ck = v.CK / sp / f"{task}_{ro}.pt"
    net.load_state_dict(torch.load(ck, map_location="cuda"))
    net.eval()
    return net, ck


def norm_max(val, b, B, signed):
    """val / max over each event (|val| for signed maps); 0 where the event's maximum is 0."""
    a = val.abs() if signed else val
    mx = torch.zeros(B, dtype=val.dtype, device=val.device).scatter_reduce(0, b, a, reduce="amax", include_self=True)
    den = mx[b]
    return torch.where(den > 0, val / den.clamp_min(1e-300), torch.zeros_like(val))


def round6(t):
    return np.round(t.detach().double().cpu().numpy(), 6).astype(np.float32) + np.float32(0.0)


def exact_ok(C, orders):
    """Exact Shapley values (all 2^C coalitions) when they cost no more evaluations than `orders` sampled player
    orders (about orders x C); otherwise antithetic permutation sampling: exact for ePIC 7 (128), sampled for hw#1
    (8,192 against 416) and 60 layers."""
    return (1 << C) <= orders * C


def regression_maps(sp, task, ro, sh, shower_idx, a, t0):
    """Grad-CAM and Shap-CAM per token of every shower (in shower_idx order) and the network output."""
    cuts = np.concatenate([[0], np.cumsum(v.READOUTS[ro])])
    C = len(cuts) - 1
    net, ck = load_net(sp, task, ro)
    sb = v.SingleBatches(sh)
    keys, cams, shaps, outs = [], [], [], []
    dev_full = dev_eff = 0.0
    bs = REG_BATCH.get(C, 512)
    for s in range(0, len(shower_idx), bs):
        ids = torch.as_tensor(shower_idx[s:s + bs], device="cuda")
        B = len(ids)
        tb = sb.batch(ids, cuts)
        act = {}

        def hook(_m, _i, o):
            o.retain_grad()
            act["a"] = o
        hk = net.xy[-1].register_forward_hook(hook)
        with torch.enable_grad():
            out = net(tb, sb.pos)
            out.sum().backward()
        hk.remove()
        cam = (act["a"].grad * act["a"]).abs().sum(1).double()
        net.zero_grad(set_to_none=True)
        P = vs.slice_parts(net, tb, sb.pos)
        if a.exact or exact_ok(C, a.orders):
            phi, f_full, f_empty = vs.exact_shapley(net, P)
        else:
            phi, f_full, f_empty = vs.sampled_shapley(net, P, a.orders, a.seed + s)
        dev_full = max(dev_full, float((f_full.double() - out.detach().double()).abs().max()))
        dev_eff = max(dev_eff, float((phi.sum(1) - (f_full.double() - f_empty.double())).abs().max()))
        b, c = tb["tok_b"], tb["tok_c"]
        sid = b * C + c
        Es = torch.zeros(B * C, dtype=torch.float64, device="cuda").index_add_(0, sid, tb["E64"])
        phi_tok = phi.double()[b, c] * tb["E64"] / Es[sid].clamp_min(1e-300)
        tw = tb["tower"]
        key = (tb["tower_ix"][tw].long() * L + tb["tower_iy"][tw].long()) * C + c.long() + (b.long() + s) * (L * L * C)
        keys.append(key.cpu().numpy())
        cams.append(round6(norm_max(cam, b, B, False)))
        shaps.append(round6(norm_max(phi_tok, b, B, True)))
        outs.append(out.detach().double().cpu().numpy())
        if (s // bs) % 500 == 0:
            log(t0, f"{sp} {task} {ro}: {s + B:,} / {len(shower_idx):,} showers")
    key = np.concatenate(keys)
    if np.any(np.diff(key) <= 0):
        raise SystemExit("token keys of the regression maps not increasing")
    log(t0, f"{sp} {task} {ro}: maps of {len(shower_idx):,} showers, {len(key):,} tokens; f(all) - output max "
            f"{dev_full:.2e}, efficiency max {dev_eff:.2e}")
    if dev_full > 1e-4 or dev_eff > 1e-4:
        raise SystemExit(f"{sp} {task} {ro}: Shapley checks failed")
    del net
    torch.cuda.empty_cache()
    return dict(key=key, cam=np.concatenate(cams), shap=np.concatenate(shaps), out=np.concatenate(outs), C=C,
                checkpoint=ck, dev_full=dev_full, dev_eff=dev_eff)


@torch.no_grad()
def seg_phi(net, tb, pos, logit_ref):
    """xy_shapcam.seg_shapcam without its bf16 reference: exact Shapley values of the energy-weighted split
    decisiveness with the slots fixed; a token outside the coalition has the event's mean token feature."""
    h = vs.xs.seg_final_tokens(net, tb, pos)
    B, b = int(tb["B"]), tb["tok_b"]
    xk = net.s_norm_in(h)
    k = net.s_k(xk).float()
    vv = net.s_v(xk).float()
    w_e = torch.log1p(tb["E"].float())[:, None]
    s = net.slot_init[None].expand(B, 2, net.d).float()
    scale = net.d ** -0.5
    for _ in range(net.slot_iters):
        q = net.s_q(net.s_norm_slot(s)).float()
        att = (torch.einsum("nd,nkd->nk", k, q[b]) * scale).softmax(1) * w_e
        den = att.new_zeros(B, 2).index_add_(0, b, att)
        num = vv.new_zeros(B, 2, net.d).index_add_(0, b, att[:, :, None] * vv[:, None, :])
        upd = num / den.clamp_min(1e-6)[:, :, None]
        s = net.s_gru(upd.reshape(-1, net.d), s.reshape(-1, net.d)).view(B, 2, net.d).float()
        s = s + net.s_ff(net.s_norm_ff(s)).float()
    q = net.s_q(net.s_norm_slot(s)).float()
    dq = (q[:, 0] - q[:, 1]) * scale * net.s_scale.float()
    logit = (k * dq[b]).sum(1)
    cnt = torch.zeros(B, device=h.device).index_add_(0, b, torch.ones_like(b, dtype=torch.float32))
    h_base = torch.zeros(B, h.shape[1], device=h.device).index_add_(0, b, h.float()) / cnt[:, None]
    k_base = net.s_k(net.s_norm_in(h_base.to(h.dtype))).float()
    logit_base = (k_base * dq).sum(1)
    w = tb["E64"] / tb["E_tot"][b]
    phi = w * ((torch.sigmoid(logit.double()) - 0.5).abs() - (torch.sigmoid(logit_base.double()) - 0.5).abs()[b])
    return phi, float((logit - logit_ref).abs().max())


def seg_batch(net, pb, sel, cuts):
    """One batch of pairs: tokens, metrics, oriented A share, Grad-CAM and Shap-CAM per token."""
    pos, ex = pb.pos, pb.exists
    tb = pb.batch(sel, cuts, merge=True)
    with torch.no_grad():
        logit = net(tb, pos, ex).float()
    p = torch.sigmoid(logit)
    m = tr.event_metrics(p, tb)
    b = tb["tok_b"]
    B = int(tb["B"])
    swap = torch.as_tensor(m["swapped"], device="cuda")
    po = torch.where(swap[b], 1.0 - p.double(), p.double())
    act = {}

    def hook(_m, _i, o):
        o.retain_grad()
        act["a"] = o
    hk = net.xy_out.register_forward_hook(hook)
    with torch.enable_grad():
        q = torch.sigmoid(net(tb, pos, ex).float())
        w = tb["E"].float()
        num = torch.zeros(B, device="cuda").index_add_(0, b, w * (q - 0.5).abs())
        den = torch.zeros(B, device="cuda").index_add_(0, b, w)
        (num / den.clamp_min(1e-12)).sum().backward()
    hk.remove()
    cam = (act["a"].grad * act["a"]).abs().sum(1).double()
    net.zero_grad(set_to_none=True)
    phi, dev = seg_phi(net, tb, pos, logit)
    tw = tb["tower"]
    C = int(tb["C"])
    key = ((b.long() * L + tb["tower_ix"][tw].long()) * L + tb["tower_iy"][tw].long()) * C + tb["tok_c"].long()
    return dict(m=m, key=key.cpu().numpy(), po=po.cpu().numpy(), cam=round6(norm_max(cam, b, B, False)),
                shap=round6(norm_max(phi, b, B, True)), dev=dev)


# ------------------------------------------------------------------------------------------------------------ rows --
def gather(h, sidx):
    """(pair position, hit index) of all hits of the showers sidx (positions in the loaded hit arrays)."""
    cnt = h["count"][sidx]
    j = np.repeat(np.arange(len(sidx), dtype=np.int64), cnt)
    first = np.repeat(h["start"][sidx] - np.concatenate([[0], np.cumsum(cnt)[:-1]]), cnt)
    return j, first + np.arange(int(cnt.sum()), dtype=np.int64)


def lookup(sorted_keys, keys, what):
    pos = np.searchsorted(sorted_keys, keys)
    pos = np.clip(pos, 0, len(sorted_keys) - 1)
    if not np.array_equal(sorted_keys[pos], keys):
        raise SystemExit(f"{int(np.sum(sorted_keys[pos] != keys))} hits without their {what} token")
    return pos


def frames(cx, cy, cz, p0, th, ph):
    """Centroids in the translated and local frames of the guide's rebuild rule (float64)."""
    xt, yt, zt = cx - p0[0], cy - p0[1], cz - p0[2]
    ct, st, cp, sp_ = np.cos(th), np.sin(th), np.cos(ph), np.sin(ph)
    xl = xt * ct * cp + yt * ct * sp_ - zt * st
    yl = -xt * sp_ + yt * cp
    zl = xt * st * cp + yt * st * sp_ + zt * ct
    return (xt, yt, zt), (xl, yl, zl)


def build_rows(pairs, h, reg, seg, lut, C):
    """The rows of one batch of pairs (DataFrame-like dict of numpy arrays in COLUMNS order, sorted by SORT_KEY)."""
    n = len(pairs)
    pa_ = pairs.hit_a.to_numpy()
    pb_ = pairs.hit_b.to_numpy()
    ja, ha = gather(h, pa_)
    jb, hb = gather(h, pb_)
    j = np.concatenate([ja, jb])
    hit = np.concatenate([ha, hb])
    origin = np.concatenate([np.zeros(len(ha), np.int8), np.ones(len(hb), np.int8)])
    ix, iy, k = (h[c][hit].astype(np.int64) for c in ("ix", "iy", "k"))
    x, y, z, e, cid = h["x"][hit], h["y"][hit], h["z"][hit], h["energy"][hit], h["cellID"][hit]
    order = np.lexsort((cid, z, origin, j))
    j, hit, origin, ix, iy, k, x, y, z, e, cid = (q[order] for q in (j, hit, origin, ix, iy, k, x, y, z, e, cid))
    c = lut[k]
    # segmentation: the pair's token of the hit
    tpos = lookup(seg["key"], ((j * L + ix) * L + iy) * C + c, "segmentation")
    # the true A share of the 60-layer cell
    cell = ((j * L + ix) * L + iy) * 64 + k
    isa = origin == 0
    ka, ea = cell[isa], e[isa]
    kb, eb = cell[~isa], e[~isa]
    oa, ob = np.argsort(ka), np.argsort(kb)
    other = np.zeros(len(cell))
    pa_in_b = np.clip(np.searchsorted(kb[ob], ka), 0, max(len(kb) - 1, 0))
    hit_ab = kb[ob][pa_in_b] == ka
    other_a = np.where(hit_ab, eb[ob][pa_in_b], 0.0)
    pb_in_a = np.clip(np.searchsorted(ka[oa], kb), 0, max(len(ka) - 1, 0))
    hit_ba = ka[oa][pb_in_a] == kb
    other_b = np.where(hit_ba, ea[oa][pb_in_a], 0.0)
    other[isa], other[~isa] = other_a, other_b
    tot = e + other
    if np.any(tot <= 0):
        raise SystemExit("a cell without energy")
    true_a = np.where(isa, e, other) / tot
    # the row's shower: regression maps and outputs
    rank = np.where(isa, pa_[j], pb_[j])                      # the row's shower: position in the loaded showers = maps
    rkey = rank * (L * L * C) + (ix * L + iy) * C + c
    cols = {}
    for task in ("angle", "energy"):
        r = reg[task]
        rp = lookup(r["key"], rkey, task)
        pred = r["pred"][rank]
        cols[f"{task}_absolute_pred"] = pred
        cols[f"{task}_absolute_true"] = r["true"][rank]
        cols[f"{task}_absolute_gradcam"] = r["cam"][rp]
        cols[f"{task}_absolute_shapcam"] = r["shap"][rp]
    cols["segmentation_absolute_pred"] = seg["po"][tpos]
    cols["segmentation_absolute_true"] = true_a
    cols["segmentation_absolute_gradcam"] = seg["cam"][tpos]
    cols["segmentation_absolute_shapcam"] = seg["shap"][tpos]
    # per-pair values
    mom = {s: pairs[f"p_{s}"].to_numpy()[j] for s in "ab"}
    th = {s: pairs[f"th_{s}"].to_numpy()[j] for s in "ab"}
    ph = {s: pairs[f"ph_{s}"].to_numpy()[j] for s in "ab"}
    # centroids: the rows of each (pair, origin) are contiguous after the sort
    g = j * 2 + origin
    gs = np.flatnonzero(np.concatenate([[True], g[1:] != g[:-1]]))
    if len(gs) != 2 * n:
        raise SystemExit("a shower without rows in a pair")
    xd, yd, zd = x.astype(np.float64), y.astype(np.float64), z.astype(np.float64)
    W = np.add.reduceat(e, gs)
    cxg, cyg, czg = (np.add.reduceat(e * q, gs) / W for q in (xd, yd, zd))
    use = e > 0
    zmin = np.minimum.reduceat(np.where(use, zd, np.inf), gs)
    first = use & (zd == np.repeat(zmin, np.diff(np.append(gs, len(g)))))
    xr = np.minimum.reduceat(np.where(first, xd, np.inf), gs)
    yr = np.minimum.reduceat(np.where(first, yd, np.inf), gs)
    rep = lambda q: np.repeat(q, np.diff(np.append(gs, len(g))))  # noqa: E731
    w0 = np.add.reduceat(np.where(first, e, 0.0), gs)
    p0x = xr + np.add.reduceat(np.where(first, (xd - rep(xr)) * e, 0.0), gs) / w0
    p0y = yr + np.add.reduceat(np.where(first, (yd - rep(yr)) * e, 0.0), gs) / w0
    p0 = (p0x, p0y, zmin)
    thg = np.where(np.arange(2 * n) % 2 == 0, pairs.th_a.to_numpy().repeat(2), pairs.th_b.to_numpy().repeat(2)).astype(np.float64)
    phg = np.where(np.arange(2 * n) % 2 == 0, pairs.ph_a.to_numpy().repeat(2), pairs.ph_b.to_numpy().repeat(2)).astype(np.float64)
    tr_, lo_ = frames(cxg, cyg, czg, p0, thg, phg)
    cent = {}
    for suffix, (qx, qy, qz) in (("", (cxg, cyg, czg)), ("_trans", tr_), ("_local", lo_)):
        A = np.stack([qx[0::2], qy[0::2], qz[0::2]], 1)
        Bc = np.stack([qx[1::2], qy[1::2], qz[1::2]], 1)
        for i, axis in enumerate("xyz"):
            cent[f"centroid_A_{axis}{suffix}"] = A[:, i][j]
            cent[f"centroid_B_{axis}{suffix}"] = Bc[:, i][j]
        cent[f"centroid_AB_distance{suffix}"] = np.sqrt(((A - Bc) ** 2).sum(1))[j]
    out = {
        "event_number": pairs.pair.to_numpy()[j].astype(np.int32),
        "overlap": pairs.overlap.to_numpy()[j].astype(np.int16),
        "cellID": cid.astype(np.int64), "x": x, "y": y, "z": z, "energy": e.astype(np.float64),
        "particle_origin": origin,
        "incoming_momentum_A": mom["a"], "incoming_momentum_B": mom["b"],
        "incoming_theta_A": th["a"], "incoming_theta_B": th["b"],
        "incoming_phi_A": ph["a"], "incoming_phi_B": ph["b"], **cent, **cols,
    }
    return out, len(j)


def to_table(cols, n):
    arrays = []
    for f in SCHEMA:
        name = f.name
        if name == "particle_origin":
            arr = pa.DictionaryArray.from_arrays(pa.array(cols[name]), pa.array(["A", "B"])).cast(pa.string())
        elif name in ZERO_COLUMNS:
            arr = pa.array(np.zeros(n, np.float32))
        else:
            val = np.asarray(cols[name])
            if f.type == pa.float32():
                val = val.astype(np.float32) + np.float32(0.0)          # -0.0 -> +0.0
            elif f.type == pa.float64():
                val = val.astype(np.float64) + 0.0
            arr = pa.array(val, type=f.type)
        arrays.append(arr)
    return pa.Table.from_arrays(arrays, schema=SCHEMA)


class PartWriter:
    """Parts of whole events; every row group ROW_GROUP_ROWS rows except the last of a part."""

    def __init__(self, out):
        self.out, self.parts, self.writer, self.carry = out, [], None, None
        self.opts = writer_options()

    def open(self):
        self.path = self.out / f"part-{len(self.parts):05d}.parquet"
        self.writer = pq.ParquetWriter(self.path.as_posix(), SCHEMA, **self.opts)
        self.rows, self.ev_lo, self.ev_hi = 0, None, None

    def write(self, table):
        if self.writer is None:
            self.open()
        block = pa.concat_tables([self.carry, table]) if self.carry is not None else table
        full = (block.num_rows // ROW_GROUP_ROWS) * ROW_GROUP_ROWS
        if full:
            self.writer.write_table(block.slice(0, full), row_group_size=ROW_GROUP_ROWS)
        self.carry = block.slice(full) if block.num_rows > full else None
        ev = table.column("event_number").to_numpy()
        self.ev_lo = int(ev.min()) if self.ev_lo is None else min(self.ev_lo, int(ev.min()))
        self.ev_hi = int(ev.max()) if self.ev_hi is None else max(self.ev_hi, int(ev.max()))
        self.rows += table.num_rows

    def close(self):
        if self.writer is None:
            return
        if self.carry is not None and self.carry.num_rows:
            self.writer.write_table(self.carry, row_group_size=ROW_GROUP_ROWS)
        self.writer.close()
        self.parts.append(dict(file=self.path.name, rows=self.rows, event_min=self.ev_lo, event_max=self.ev_hi,
                               bytes=self.path.stat().st_size))
        self.writer, self.carry = None, None


# ---------------------------------------------------------------------------------------------------------- export --
def export(a):
    t0 = time.time()
    torch.use_deterministic_algorithms(True, warn_only=True)
    sp, ro = a.species, a.readout
    widths = v.READOUTS[ro]
    cuts = np.concatenate([[0], np.cumsum(widths)])
    C = len(widths)
    lut = np.repeat(np.arange(C), widths)
    name = f"v3_{sp}_{ro}"
    out = Path(a.out) / name
    tmp = Path(a.out) / f".{name}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    # pairs (the final scoring's order) and showers
    sh = v.Showers(sp)
    tab = pq.read_table(v.PAIRS / f"pairs_{v.PAIR_SET[sp]}" / "part-00000.parquet").to_pandas()
    pairs_all = np.stack([sh.index_of(tab.event_a.to_numpy()), sh.index_of(tab.event_b.to_numpy())], 1)
    pb = v.PairBatches(sh, pairs_all)
    ids = np.flatnonzero(tab.split.to_numpy() == a.split)
    if a.limit:
        ids = ids[:a.limit]
    pt = tab.iloc[ids].reset_index(drop=True)
    sa, sb_ = pairs_all[ids, 0], pairs_all[ids, 1]
    showers = np.unique(np.concatenate([sa, sb_]))
    events = sh.event[showers]
    if np.any(np.floor(sh.momentum[showers].astype(np.float32)) != sh.bin[showers]):
        raise SystemExit("incoming_momentum_bin differs from floor(momentum) for a shower of these pairs")
    log(t0, f"{sp} {ro}: {len(ids):,} {a.split} pairs, {len(showers):,} showers")
    con = duckdb.connect()
    con.execute(f"SET threads TO {a.threads}")
    dtmp = Path(a.out) / f".duckdb_tmp_{name}"
    con.execute(f"SET temp_directory = '{dtmp}'")
    h = load_hits(con, sp, events, t0)
    con.close()
    shutil.rmtree(dtmp, ignore_errors=True)
    check_against_cache(sp, h, showers, t0)
    hit_pos = np.full(len(sh.event), -1, np.int64)
    hit_pos[showers] = np.arange(len(showers))
    pt["hit_a"], pt["hit_b"] = hit_pos[sa], hit_pos[sb_]
    for s, col in (("a", sa), ("b", sb_)):
        pt[f"p_{s}"] = sh.momentum[col].astype(np.float32)
        pt[f"th_{s}"] = sh.theta[col].astype(np.float32)
        pt[f"ph_{s}"] = np.load(v.DATA / sp / "phi.npy")[col].astype(np.float32)
    # regression maps of every shower, and the final scoring's predictions
    reg = {}
    for task in ("energy", "angle"):
        r = regression_maps(sp, task, ro, sh, showers, a, t0)
        z = np.load(v.RES / sp / f"{task}_{ro}_test.npz")
        loc = np.searchsorted(z["event_number"], events)
        if not np.array_equal(z["event_number"][loc], events):
            raise SystemExit(f"{task}: a shower missing from the final scoring")
        official = z["out"][loc]
        r["dev_official"] = float(np.abs(official - r["out"]).max())
        if r["dev_official"] > 1e-4:
            raise SystemExit(f"{task}: outputs differ from the final scoring by {r['dev_official']:.2e}")
        r["pred"] = (np.exp(official) if task == "energy" else official).astype(np.float32)
        r["true"] = (sh.momentum[showers] if task == "energy" else sh.theta[showers]).astype(np.float32)
        log(t0, f"{sp} {task} {ro}: outputs within {r['dev_official']:.2e} of the final scoring")
        reg[task] = r
    # segmentation, rows and parts
    net, ck_seg = load_net(sp, "seg", ro)
    zs = np.load(v.RES / sp / f"seg_{ro}_test.npz")
    off = {int(p): i for i, p in enumerate(zs["pair"])}
    writer = PartWriter(tmp)
    rows_total, dev_seg, dev_mae, dev_logit = 0, 0.0, 0.0, 0.0
    cells = (pt.cells_a.to_numpy().astype(np.int64) + pt.cells_b.to_numpy())
    for s in range(0, len(ids), SEG_BATCH):
        sel = torch.as_tensor(ids[s:s + SEG_BATCH], device="cuda")
        seg = seg_batch(net, pb, sel, cuts)
        dev_logit = max(dev_logit, seg["dev"])
        oi = np.array([off[int(p)] for p in pt.pair.to_numpy()[s:s + SEG_BATCH]])
        dev_seg = max(dev_seg, float(np.abs(seg["m"]["mae_layer"] - zs["mae_layer"][oi]).max()))
        cols, n = build_rows(pt.iloc[s:s + SEG_BATCH], h, reg, seg, lut, C)
        if n != int(cells[s:s + SEG_BATCH].sum()):
            raise SystemExit("rows differ from the pair table's cell counts")
        # MAE_w60 from the rows (float64), against the scoring's
        jj = np.searchsorted(pt.pair.to_numpy()[s:s + SEG_BATCH], cols["event_number"])
        wsum = np.bincount(jj, cols["energy"])
        mae = np.bincount(jj, cols["energy"] * np.abs(cols["segmentation_absolute_pred"] - cols["segmentation_absolute_true"])) / wsum
        dev_mae = max(dev_mae, float(np.abs(mae - zs["mae_layer"][oi]).max()))
        if writer.writer is not None and writer.rows + n > ROWS_PER_PART:
            writer.close()
        writer.write(to_table(cols, n))
        rows_total += n
        if (s // SEG_BATCH) % 500 == 0:
            log(t0, f"{sp} {ro}: {s + len(sel):,} / {len(ids):,} pairs, {rows_total:,} rows")
    writer.close()
    if dev_seg > 1e-9 or dev_mae > 1e-6:
        raise SystemExit(f"segmentation differs from the final scoring: metric {dev_seg:.2e}, rows {dev_mae:.2e}")
    log(t0, f"{sp} {ro}: seg metrics equal the final scoring (max {dev_seg:.1e}); MAE_w60 from the rows within {dev_mae:.1e}; "
            f"Shap-CAM logits within {dev_logit:.1e}")
    for p in writer.parts:
        p["sha256"] = sha256(tmp / p["file"])
    size = sum(p["bytes"] for p in writer.parts)
    ckpts = [reg["energy"]["checkpoint"], reg["angle"]["checkpoint"], ck_seg]
    manifest = {
        "schema": "hits_all_models", "schema_version": 2,
        "columns": [{"name": f.name, "type": str(f.type), "encoding": encoding_of(f.name)} for f in SCHEMA],
        "dropped_derivable": {c: f"= {src}" for c, src in DERIVED.items()},
        "rebuilt_at_ingest": list(FRAME_COLUMNS), "rebuild_rule": REBUILD_RULE,
        "rebuild_check": {"tolerance_mm": 0.01, "columns": {},
                          "note": "no stored frame columns to compare: the trans and local centroid columns are computed with "
                                  "this rule (P0 of each shower from its rows), and verify re-derives them from the rows"},
        "not_carried": NOT_CARRIED + TIMES, "not_carried_reason": NOT_CARRIED_REASON + "; the two contribution times: " + TIMES_REASON,
        "derivation_rules_checked_at": "float32 precision of the stored columns; 0 exceptions",
        "sort_key": list(SORT_KEY), "zero_sign": "-0.0 normalised to +0.0 in every float column",
        "nan_as_null": [], "nulls": "none: every shower of these pairs has hits, so every centroid is defined",
        "compression": "zstd level 9", "row_group_rows": ROW_GROUP_ROWS,
        "rows": rows_total, "events": len(ids), "parts": writer.parts,
        "rows_checked": "rows = cells_a + cells_b of the pair table, pair by pair",
        "event_offset_per_file": 0,
        "inputs": [
            {"file": f"lib/cache/pairs2m/pairs_{v.PAIR_SET[sp]}/part-00000.parquet", "role": "pairs (particle issue #5)",
             "split": a.split, "events": len(ids), "event_min": int(pt.pair.min()), "event_max": int(pt.pair.max()),
             "event_offset": 0, **({"first_pairs": a.limit} if a.limit else {})},
            {"file": f"lib/cache/pairs2m/{sp}_showers_2m/", "role": "single-shower hits (pack_showers.py)",
             "showers": len(showers), "rows": int(h["count"].sum())},
            *[{"file": f"lib/cache/v3/{sp}/{c.name}", "role": "network", "sha256": sha256(c)} for c in ckpts],
            *[{"file": f"lib/readout/results/v3/{sp}/{t}_{ro}_test.npz", "role": f"{t} predictions of the final scoring"}
              for t in ("energy", "angle")],
        ],
        "staging": {},
        "readout": {"name": ro, "layers_per_channel": [int(w) for w in widths]},
        "conventions": {
            "event_number": "the pair (issue #5)", "overlap": "the pair's class (issue #5): 0, 10, 20, 30, 40 (= 40+ %)",
            "rows": "one per hit of each shower; a cell hit by both is one 'A' and one 'B' row with its own energy (no 'A+B' rows)",
            "cellID": "one ID per cell position: the encoding of the events at >= 20 GeV/c of the three 2M samples (one-to-one "
                      "with the positions); in the samples a position carries one of two cellIDs and an ID can stand for two positions",
            "networks": "trained in absolute coordinates only: the local and trans network columns are 0",
            "segmentation_absolute_pred": "the network's A share of the hit's readout cell (tower x channel), oriented per pair as in the metrics",
            "segmentation_absolute_true": "the true A share of the hit's 60-layer cell: E_A / (E_A + E_B)",
            "energy_absolute_pred": "exp of the network output (GeV/c), the final scoring's", "angle_absolute_pred": "polar angle (rad), the final scoring's",
            "gradcam": "|gradient x activation| summed over the token features; seg: input of the slot attention, gradient of the "
                       "energy-weighted split decisiveness; energy, angle: output of the x-y blocks, gradient of the output; "
                       "divided by the maximum per pair (seg) or shower; rounded to 6 decimals",
            "shapcam": "Shapley values (v3_shapcam.py): seg tokens as players, exact, slots fixed; energy, angle channels as players "
                       + ("(exact)" if a.exact or exact_ok(C, a.orders) else f"({a.orders} antithetic orders)") + ", a channel's value split over its "
                       "tokens by energy; divided by the largest |value| per pair or shower; rounded to 6 decimals",
            "maps_on": "the tokens (tower x channel) at the detector's own positions; a hit takes its token's value",
        },
        "checks": {
            "segmentation_metrics_vs_final_scoring_max": dev_seg, "mae_w60_from_rows_max": dev_mae,
            "energy_outputs_vs_final_scoring_max": reg["energy"]["dev_official"],
            "angle_outputs_vs_final_scoring_max": reg["angle"]["dev_official"],
            "shapley_efficiency_max": max(reg["energy"]["dev_eff"], reg["angle"]["dev_eff"]),
            "hits_equal_network_inputs": True,
        },
        "tool": {"name": "lib/scripts/v3_dashboard.py", "version": TOOL_VERSION, "pyarrow": pa.__version__,
                 "duckdb": duckdb.__version__, "torch": torch.__version__, "numpy": np.__version__,
                 "python": sys.version.split()[0]},
        "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    (tmp / "_manifest.json").write_text(json.dumps(manifest, indent=1))
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    log(t0, f"done: {out}: {rows_total:,} rows, {len(ids):,} pairs, {len(writer.parts)} part(s), {size / 1e9:.3f} GB "
            f"({size / max(rows_total, 1):.2f} B/row)")


# ---------------------------------------------------------------------------------------------------------- verify --
def verify(a):
    """Independent checks of a written table (DuckDB and pyarrow; nothing of the export's state)."""
    t0 = time.time()
    root = Path(a.out) / f"v3_{a.species}_{a.readout}"
    man = json.loads((root / "_manifest.json").read_text())
    fails = []

    def check(ok, msg):
        print(("ok   " if ok else "FAIL ") + msg, flush=True)
        if not ok:
            fails.append(msg)
    files = [root / p["file"] for p in man["parts"]]
    rows = 0
    prev_hi = -1
    for p, f in zip(man["parts"], files):
        meta = pq.ParquetFile(f).metadata
        sch = pq.read_schema(f)
        check(sch.names == COLUMNS and all(sch.field(c).type == SCHEMA.field(c).type for c in COLUMNS), f"{f.name}: the 67 columns and types")
        rg = [meta.row_group(i).num_rows for i in range(meta.num_row_groups)]
        check(all(r == ROW_GROUP_ROWS for r in rg[:-1]) and rg[-1] <= ROW_GROUP_ROWS, f"{f.name}: row groups of {ROW_GROUP_ROWS:,}")
        check(meta.num_rows == p["rows"] and f.stat().st_size == p["bytes"] and sha256(f) == p["sha256"], f"{f.name}: rows, bytes, SHA-256")
        check(p["event_min"] > prev_hi, f"{f.name}: events after the previous part")
        prev_hi = p["event_max"]
        rows += meta.num_rows
        encs = {meta.row_group(0).column(i).path_in_schema: meta.row_group(0).column(i).encodings for i in range(meta.num_columns)}
        bad = [c for c in COLUMNS if (encoding_of(c) == "bss") != ("BYTE_STREAM_SPLIT" in encs[c])
               or (encoding_of(c) == "dict") != any("DICTIONARY" in e for e in encs[c])]
        check(not bad, f"{f.name}: encodings as the guide ({bad[:3]})")
    check(rows == man["rows"], f"rows {rows:,} = manifest")
    con = duckdb.connect()
    con.execute(f"SET threads TO {a.threads}")
    src = f"read_parquet([{', '.join(repr(str(f)) for f in files)}], file_row_number = true, filename = true)"
    con.execute(f"CREATE VIEW t AS SELECT * FROM {src}")
    # sort order inside every part
    n_bad = con.execute("""SELECT count(*) FROM (SELECT event_number, particle_origin, z, cellID,
        lag(event_number) OVER w AS e0, lag(particle_origin) OVER w AS o0, lag(z) OVER w AS z0, lag(cellID) OVER w AS c0
        FROM t WINDOW w AS (PARTITION BY filename ORDER BY file_row_number))
        WHERE e0 IS NOT NULL AND NOT (event_number > e0 OR (event_number = e0 AND (particle_origin > o0
              OR (particle_origin = o0 AND (z > z0 OR (z = z0 AND cellID > c0))))))""").fetchone()[0]
    check(n_bad == 0, f"rows strictly increasing by {SORT_KEY} ({n_bad} not)")
    # values
    fin = " + ".join(f"count(*) FILTER (WHERE {c} IS NULL OR NOT isfinite({c}))" for c in FLOATS)
    check(con.execute(f"SELECT {fin} FROM t").fetchone()[0] == 0, "no NULL, NaN or infinity in the float columns")
    nulls = " + ".join(f"count(*) FILTER (WHERE {c} IS NULL)" for c in ("event_number", "overlap", "cellID", "particle_origin"))
    check(con.execute(f"SELECT {nulls} FROM t").fetchone()[0] == 0, "no NULL in the integer and text columns")
    negz = " + ".join(f"count(*) FILTER (WHERE {c} = 0 AND signbit({c}))" for c in FLOATS)
    check(con.execute(f"SELECT {negz} FROM t").fetchone()[0] == 0, "no -0.0")
    zero = " + ".join(f"count(*) FILTER (WHERE {c} <> 0)" for c in ZERO_COLUMNS)
    check(con.execute(f"SELECT {zero} FROM t").fetchone()[0] == 0, "the 20 local/trans network columns are 0")
    rng = con.execute(f"""SELECT
        {' + '.join(f"count(*) FILTER (WHERE {m}_absolute_gradcam < 0 OR {m}_absolute_gradcam > 1)" for m in MODELS)},
        {' + '.join(f"count(*) FILTER (WHERE abs({m}_absolute_shapcam) > 1)" for m in MODELS)},
        count(*) FILTER (WHERE segmentation_absolute_pred < 0 OR segmentation_absolute_pred > 1
                            OR segmentation_absolute_true < 0 OR segmentation_absolute_true > 1),
        count(*) FILTER (WHERE particle_origin NOT IN ('A', 'B')), count(*) FILTER (WHERE overlap NOT IN (0, 10, 20, 30, 40))
        FROM t""").fetchone()
    check(rng == (0, 0, 0, 0, 0), f"ranges: gradcam [0, 1], |shapcam| <= 1, segmentation [0, 1], origin A/B, overlap classes {rng}")
    # map normalisation: maximum 1 per pair (seg) or shower (energy, angle), unless all zero
    nm = con.execute("""SELECT
        count(*) FILTER (WHERE g NOT IN (0, 1)), count(*) FILTER (WHERE s NOT IN (0, 1)) FROM (
        SELECT max(segmentation_absolute_gradcam) g, max(abs(segmentation_absolute_shapcam)) s FROM t GROUP BY event_number)""").fetchone()
    nr = con.execute("""SELECT
        count(*) FILTER (WHERE eg NOT IN (0, 1) OR ag NOT IN (0, 1)), count(*) FILTER (WHERE es NOT IN (0, 1) OR as_ NOT IN (0, 1)) FROM (
        SELECT max(energy_absolute_gradcam) eg, max(angle_absolute_gradcam) ag, max(abs(energy_absolute_shapcam)) es,
               max(abs(angle_absolute_shapcam)) as_ FROM t GROUP BY event_number, particle_origin)""").fetchone()
    check(nm == (0, 0) and nr == (0, 0), f"maps normalised to a maximum of 1 per pair / shower {nm} {nr}")
    # constancy: per pair and per shower
    per_pair = ["overlap", "incoming_momentum_A", "incoming_momentum_B", "incoming_theta_A", "incoming_theta_B",
                "incoming_phi_A", "incoming_phi_B"] + [c for c in COLUMNS if c.startswith("centroid_")]
    q = " + ".join(f"count(DISTINCT {c}) - 1" for c in per_pair)
    check(con.execute(f"SELECT max(d) FROM (SELECT {q} AS d FROM t GROUP BY event_number)").fetchone()[0] == 0,
          "per-pair values constant within every pair")
    per_sh = [f"{m}_absolute_{k}" for m in ("angle", "energy") for k in ("pred", "true")]
    q = " + ".join(f"count(DISTINCT {c}) - 1" for c in per_sh)
    check(con.execute(f"SELECT max(d) FROM (SELECT {q} AS d FROM t GROUP BY event_number, particle_origin)").fetchone()[0] == 0,
          "angle and energy predictions and truths constant within every shower")
    sh_true = con.execute("""SELECT count(*) FILTER (WHERE particle_origin = 'A' AND (energy_absolute_true <> incoming_momentum_A
                                                                            OR angle_absolute_true <> incoming_theta_A))
                                 + count(*) FILTER (WHERE particle_origin = 'B' AND (energy_absolute_true <> incoming_momentum_B
                                                                            OR angle_absolute_true <> incoming_theta_B)) FROM t""").fetchone()[0]
    check(sh_true == 0, "energy and angle truths equal the row's shower's incoming momentum and theta")
    # cells: one row per (pair, origin, cell); a cell in both showers is one A and one B row with one position
    c1 = con.execute("""SELECT count(*) FILTER (WHERE n > 2 OR (n = 2 AND (na <> 1 OR np_ <> 1))) FROM (
        SELECT count(*) n, count(*) FILTER (WHERE particle_origin = 'A') na, count(DISTINCT (x, y, z)) np_
        FROM t GROUP BY event_number, cellID)""").fetchone()[0]
    c2 = con.execute("SELECT count(*) FROM (SELECT 1 FROM t GROUP BY event_number, x, y, z HAVING count(DISTINCT cellID) > 1)").fetchone()[0]
    c3 = con.execute("SELECT count(*) FROM (SELECT cellID FROM t GROUP BY cellID HAVING count(DISTINCT (x, y, z)) > 1)").fetchone()[0]
    check(c1 == 0 and c2 == 0 and c3 == 0, f"cells: shared cells are one A + one B row, one cellID per position and vice versa ({c1}, {c2}, {c3})")
    # rows per pair against the pair table, and MAE_w60 against the final scoring
    pairs = pq.read_table(v.PAIRS / f"pairs_{v.PAIR_SET[a.species]}" / "part-00000.parquet",
                          columns=["pair", "cells_a", "cells_b", "overlap"]).to_pandas()
    con.register("pairs_df", pairs)
    bad = con.execute("""SELECT count(*) FROM (SELECT event_number, count(*) n, any_value(overlap) o,
        count(*) FILTER (WHERE particle_origin = 'A') na FROM t GROUP BY event_number) r JOIN pairs_df p ON p.pair = r.event_number
        WHERE r.n <> p.cells_a + p.cells_b OR r.na <> p.cells_a OR r.o <> p.overlap""").fetchone()[0]
    n_ev = con.execute("SELECT count(DISTINCT event_number) FROM t").fetchone()[0]
    check(bad == 0 and n_ev == man["events"], f"rows per pair = cells_a + cells_b, overlap = the pair's class ({bad} not); {n_ev:,} pairs")
    zs = np.load(v.RES / a.species / f"seg_{a.readout}_test.npz")
    con.register("seg_df", pd.DataFrame({"pair": zs["pair"], "mae": zs["mae_layer"]}))
    dm = con.execute("""SELECT max(abs(m.mae - s.mae)), count(*) FROM (SELECT event_number,
        sum(energy * abs(segmentation_absolute_pred - segmentation_absolute_true)) / sum(energy) mae FROM t GROUP BY event_number) m
        JOIN seg_df s ON s.pair = m.event_number""").fetchone()
    check(dm[1] == n_ev and dm[0] < 1e-6, f"MAE_w60 from the rows equals the final scoring's (max |diff| {dm[0]:.2e} over {dm[1]:,} pairs)")
    # the energy of shower A after the split, Ê_A / E_A - 1, from the rows against the final scoring's ea_rel
    con.register("ea_df", pd.DataFrame({"pair": zs["pair"], "ea": zs["ea_rel"]}))
    de = con.execute("""SELECT max(abs(m.ea - s.ea)), count(*) FROM (SELECT event_number,
        sum(energy * segmentation_absolute_pred) / sum(energy) FILTER (WHERE particle_origin = 'A') - 1 ea FROM t GROUP BY event_number) m
        JOIN ea_df s ON s.pair = m.event_number""").fetchone()
    check(de[1] == n_ev and de[0] < 1e-4, f"Ê_A/E_A - 1 from the rows equals the final scoring's (max |diff| {de[0]:.2e} over {de[1]:,} pairs)")
    for task in ("energy", "angle"):
        z = np.load(v.RES / a.species / f"{task}_{a.readout}_test.npz")
        pred = np.exp(z["out"]) if task == "energy" else z["out"]
        con.register("reg_df", pd.DataFrame({"p": pred.astype(np.float32), "truth": z["truth"].astype(np.float32)}))
        n_t = con.execute(f"""SELECT count(*) FROM (SELECT DISTINCT {task}_absolute_pred p, {task}_absolute_true tr FROM t) r
            ANTI JOIN reg_df d ON d.p = r.p AND d.truth = r.tr""").fetchone()[0]
        con.unregister("reg_df")
        check(n_t == 0, f"{task}: every (prediction, truth) of the table is a test shower's of the final scoring ({n_t} not)")
    # the guide's frame rule: trans and local centroids from the rows
    dev = con.execute("""WITH s AS (SELECT event_number ev, particle_origin o, CAST(x AS DOUBLE) x, CAST(y AS DOUBLE) y,
            CAST(z AS DOUBLE) z, energy e FROM t WHERE energy > 0),
        lay AS (SELECT ev, o, min(z) z0 FROM s GROUP BY ev, o),
        ref AS (SELECT s.ev, s.o, lay.z0, min(s.x) xr, min(s.y) yr FROM s JOIN lay USING (ev, o) WHERE s.z = lay.z0 GROUP BY ALL),
        p0 AS (SELECT s.ev, s.o, ref.z0 pz, ref.xr + sum((s.x - ref.xr) * s.e) / sum(s.e) px, ref.yr + sum((s.y - ref.yr) * s.e) / sum(s.e) py
               FROM s JOIN ref USING (ev, o) WHERE s.z = ref.z0 GROUP BY s.ev, s.o, ref.z0, ref.xr, ref.yr),
        c AS (SELECT event_number ev, any_value(centroid_A_x) c_ax, any_value(centroid_A_y) c_ay, any_value(centroid_A_z) c_az,
              any_value(centroid_B_x) c_bx, any_value(centroid_B_y) c_by, any_value(centroid_B_z) c_bz,
              any_value(centroid_A_x_trans) c_axt, any_value(centroid_A_y_trans) c_ayt, any_value(centroid_A_z_trans) c_azt,
              any_value(centroid_B_x_trans) c_bxt, any_value(centroid_B_y_trans) c_byt, any_value(centroid_B_z_trans) c_bzt FROM t GROUP BY 1)
        SELECT max(greatest(abs(c.c_ax - pa.px - c.c_axt), abs(c.c_ay - pa.py - c.c_ayt), abs(c.c_az - pa.pz - c.c_azt),
                            abs(c.c_bx - pb.px - c.c_bxt), abs(c.c_by - pb.py - c.c_byt), abs(c.c_bz - pb.pz - c.c_bzt)))
        FROM c JOIN p0 pa ON pa.ev = c.ev AND pa.o = 'A' JOIN p0 pb ON pb.ev = c.ev AND pb.o = 'B'""").fetchone()[0]
    check(dev < 0.01, f"trans centroids = absolute centroids - P0 of the guide's rule (max {dev:.2e} mm)")
    sz = sum(p["bytes"] for p in man["parts"])
    print(f"{root.name}: {man['rows']:,} rows, {man['events']:,} pairs, {sz / 1e9:.3f} GB ({sz / man['rows']:.2f} B/row); "
          f"{len(fails)} FAIL; {time.time() - t0:.0f} s", flush=True)
    if fails:
        raise SystemExit(1)


class SubsetShowers(v.Showers):
    """Only the given showers of a species on the GPU (indices into the full store, ascending)."""

    def __init__(self, species, keep):
        d = v.DATA / species
        self.dev = torch.device("cuda")
        ptr = np.load(d / "ptr.npy")
        cnt = ptr[keep + 1] - ptr[keep]
        rows = np.repeat(ptr[keep] - np.concatenate([[0], np.cumsum(cnt)[:-1]]), cnt) + np.arange(int(cnt.sum()))
        self.ptr = torch.as_tensor(np.concatenate([[0], np.cumsum(cnt)]), device=self.dev)
        for n in ("ix", "iy", "k", "e"):
            setattr(self, n, torch.as_tensor(np.load(d / f"{n}.npy", mmap_mode="r")[rows], device=self.dev))
        self.pos = torch.as_tensor(np.load(d / "pos.npy") / 1000.0, device=self.dev).float()
        self.exists = torch.as_tensor(np.load(d / "exists.npy"), device=self.dev)
        self.event = np.load(d / "event_number.npy")[keep]


def spotcheck(a):
    """A second, independent look at a written table: a.limit random pairs rebuilt from the raw shower tables.
    Re-derived here with their own code: the hit sets (position, energy), the canonical cellIDs, the per-shower values,
    the true A share, the centroids (absolute, translated by the guide's P0 rule, local) and the hit-to-token mapping;
    the networks' values are recomputed for these pairs and showers in other batches (exact Shap-CAM only; the sampled
    60-layer Shap-CAM depends on its batch's random orders) and compared row by row."""
    import pyarrow.dataset as ds
    t0 = time.time()
    torch.use_deterministic_algorithms(True, warn_only=True)
    sp, ro = a.species, a.readout
    widths = v.READOUTS[ro]
    cuts = np.concatenate([[0], np.cumsum(widths)])
    C = len(widths)
    root = Path(a.out) / f"v3_{sp}_{ro}"
    man = json.loads((root / "_manifest.json").read_text())
    exact = "(exact)" in man["conventions"]["shapcam"]
    tab = pq.read_table(v.PAIRS / f"pairs_{v.PAIR_SET[sp]}" / "part-00000.parquet").to_pandas()
    test = tab[tab.split == "test"]
    rng = np.random.default_rng(a.seed + 7)
    pick = test.iloc[np.sort(rng.choice(len(test), a.limit or 32, replace=False))].reset_index(drop=True)
    con = duckdb.connect()
    files = ", ".join(repr(str(f)) for f in sorted(root.glob("part-*.parquet")))
    got = con.execute(f"SELECT * FROM read_parquet([{files}]) WHERE event_number IN ({', '.join(map(str, pick.pair))}) "
                      "ORDER BY event_number, particle_origin, z, cellID").df()
    events = np.unique(np.concatenate([pick.event_a, pick.event_b]))
    raw = ds.dataset(str(v.PAIRS / f"{sp}_showers_2m"), format="parquet").to_table(
        filter=ds.field("event_number").isin(events.astype(np.int32))).to_pandas()
    every = " UNION ALL ".join(f"SELECT x, y, z, cellID FROM {shower_src(q)} WHERE incoming_momentum >= 20" for q in v.PAIR_SET)
    con.register("need", raw[["x", "y", "z"]].drop_duplicates())
    cmap = con.execute(f"SELECT x, y, z, min(cellID) AS cid, count(DISTINCT cellID) AS n FROM ({every}) e "
                       "SEMI JOIN need USING (x, y, z) GROUP BY x, y, z").df()
    if (cmap.n != 1).any():
        raise SystemExit("a position with two cellIDs at >= 20 GeV/c")
    cid = {(r.x, r.y, r.z): int(r.cid) for r in cmap.itertuples()}
    lat = np.load(v.LIB / "cache" / f"readout_lattice_{sp}.npz")
    to_ix = lambda x: towers.to_index(np.asarray(x, np.float64), lat["xs"], lat["cl"]).astype(np.int64)  # noqa: E731
    to_iy = lambda y: towers.to_index(np.asarray(y, np.float64), lat["ys"], np.arange(len(lat["ys"]))).astype(np.int64)  # noqa: E731
    lut = np.repeat(np.arange(C), widths)
    # the networks' values for these pairs and showers, in batches of their own
    sh_idx = np.searchsorted(np.load(v.DATA / sp / "event_number.npy"), events)
    store = SubsetShowers(sp, sh_idx)
    local = {int(e): i for i, e in enumerate(events)}
    pb = v.PairBatches(store, np.stack([[local[int(e)] for e in pick.event_a], [local[int(e)] for e in pick.event_b]], 1))
    net, _ = load_net(sp, "seg", ro)
    seg = seg_batch(net, pb, torch.arange(len(pick), device="cuda"), cuts)
    del net
    reg = {}
    for task in ("energy", "angle"):
        b = argparse.Namespace(**{**vars(a), "exact": exact})
        reg[task] = regression_maps(sp, task, ro, store, np.arange(len(events)), b, t0)
    worst = dict(rows=0, cellID=0, const=0.0, truth=0.0, centroid=0.0, seg_pred=0.0, seg_maps=0.0, reg_gradcam=0.0, reg_shapcam=0.0,
                 reg_pred=0.0)
    for j, pr in pick.iterrows():
        g = got[got.event_number == pr.pair]
        exp_rows = []
        sh = {}
        for o, ev in (("A", pr.event_a), ("B", pr.event_b)):
            r = raw[raw.event_number == ev]
            sh[o] = r
            exp_rows += [(o, x, y, z, e) for x, y, z, e in zip(r.x, r.y, r.z, r.energy)]
        have = sorted(zip(g.particle_origin, g.x, g.y, g.z, g.energy))
        worst["rows"] += int(sorted(exp_rows) != have)
        worst["cellID"] += int(sum(cid[(x, y, z)] != c for x, y, z, c in zip(g.x, g.y, g.z, g.cellID)))
        for o in "AB":
            r = sh[o].iloc[0]
            for col, val in ((f"incoming_momentum_{o}", r.incoming_momentum), (f"incoming_theta_{o}", r.incoming_theta),
                             (f"incoming_phi_{o}", r.incoming_phi)):
                worst["const"] = max(worst["const"], float(np.abs(g[col].to_numpy() - val).max()))
        # true A share of the 60-layer cell
        ea = {(x, y, z): e for x, y, z, e in zip(sh["A"].x, sh["A"].y, sh["A"].z, sh["A"].energy)}
        eb = {(x, y, z): e for x, y, z, e in zip(sh["B"].x, sh["B"].y, sh["B"].z, sh["B"].energy)}
        tt = [ea.get((x, y, z), 0.0) / (ea.get((x, y, z), 0.0) + eb.get((x, y, z), 0.0)) for x, y, z in zip(g.x, g.y, g.z)]
        worst["truth"] = max(worst["truth"], float(np.abs(np.asarray(tt) - g.segmentation_absolute_true.to_numpy()).max()))
        # centroids: absolute, translated (P0 of the guide's rule) and local
        for o in "AB":
            r = sh[o]
            x, y, z, e = (r[c].to_numpy(np.float64) for c in ("x", "y", "z", "energy"))
            c = np.array([np.sum(e * x), np.sum(e * y), np.sum(e * z)]) / e.sum()
            z0 = z[e > 0].min()
            m0 = (z == z0) & (e > 0)
            xr, yr = x[m0].min(), y[m0].min()
            p0 = np.array([xr + np.sum((x[m0] - xr) * e[m0]) / e[m0].sum(), yr + np.sum((y[m0] - yr) * e[m0]) / e[m0].sum(), z0])
            th, ph = float(np.float32(r.incoming_theta.iloc[0])), float(np.float32(r.incoming_phi.iloc[0]))
            t_ = c - p0
            loc = np.array([t_[0] * np.cos(th) * np.cos(ph) + t_[1] * np.cos(th) * np.sin(ph) - t_[2] * np.sin(th),
                            -t_[0] * np.sin(ph) + t_[1] * np.cos(ph),
                            t_[0] * np.sin(th) * np.cos(ph) + t_[1] * np.sin(th) * np.sin(ph) + t_[2] * np.cos(th)])
            for suffix, vec in (("", c), ("_trans", t_), ("_local", loc)):
                for i, axis in enumerate("xyz"):
                    worst["centroid"] = max(worst["centroid"], float(np.abs(g[f"centroid_{o}_{axis}{suffix}"].to_numpy() - vec[i]).max()))
        # the hit-to-token mapping: tower and channel of every row, its token's values
        ix, iy = to_ix(g.x), to_iy(g.y)
        k = np.rint((g.z.to_numpy(np.float64) - Z_FIRST) / PITCH).astype(np.int64)
        key = ((j * L + ix) * L + iy) * C + lut[k]
        pos = np.searchsorted(seg["key"], key)
        if not np.array_equal(seg["key"][pos], key):
            raise SystemExit("a row without its segmentation token")
        worst["seg_pred"] = max(worst["seg_pred"], float(np.abs(seg["po"][pos] - g.segmentation_absolute_pred.to_numpy()).max()))
        worst["seg_maps"] = max(worst["seg_maps"], float(np.abs(seg["cam"][pos] - g.segmentation_absolute_gradcam.to_numpy()).max()),
                                float(np.abs(seg["shap"][pos] - g.segmentation_absolute_shapcam.to_numpy()).max()))
        for task in ("energy", "angle"):
            r = reg[task]
            for o, ev in (("A", pr.event_a), ("B", pr.event_b)):
                m = (g.particle_origin == o).to_numpy()
                rk = (local[int(ev)] * (L * L * C)) + (ix[m] * L + iy[m]) * C + lut[k[m]]
                pos = np.searchsorted(r["key"], rk)
                if not np.array_equal(r["key"][pos], rk):
                    raise SystemExit(f"a row without its {task} token")
                worst["reg_gradcam"] = max(worst["reg_gradcam"], float(np.abs(r["cam"][pos] - g[f"{task}_absolute_gradcam"].to_numpy()[m]).max()))
                if exact:
                    worst["reg_shapcam"] = max(worst["reg_shapcam"],
                                               float(np.abs(r["shap"][pos] - g[f"{task}_absolute_shapcam"].to_numpy()[m]).max()))
                pred = np.exp(r["out"][local[int(ev)]]) if task == "energy" else r["out"][local[int(ev)]]
                worst["reg_pred"] = max(worst["reg_pred"], float(np.abs(g[f"{task}_absolute_pred"].to_numpy()[m] - pred).max() / abs(pred)))
    # the maps (in units of each event's map scale): recomputed in other batches, the fp32 rounding of the network
    # outputs and gradients (about 1e-6) moves them by up to a few 1e-4 (an exact Shapley value sums differences of 2^C
    # outputs); a row mapped to a wrong token would differ by O(1)
    tol = dict(rows=0, cellID=0, const=0.0, truth=1e-6, centroid=0.01, seg_pred=1e-5, seg_maps=1e-3, reg_gradcam=1e-3,
               reg_shapcam=1e-3, reg_pred=1e-5)
    fails = [k for k in tol if worst[k] > tol[k]]
    print(f"v3_{sp}_{ro}: {len(pick)} random pairs rebuilt from the raw showers; " + ", ".join(
        f"{k} {worst[k]:.2g}" for k in worst) + ("" if exact else "; sampled Shap-CAM not recomputed") + f"; {len(fails)} FAIL {fails}",
          flush=True)
    if fails:
        raise SystemExit(1)


def sampling(a):
    """Exact against sampled (a.orders antithetic orders) Shapley values of the regression networks of a readout on
    a.limit random test showers: per shower, |phi_sampled - phi_exact| / max |phi_exact| (the scale of the maps)."""
    torch.use_deterministic_algorithms(True, warn_only=True)
    cuts = np.concatenate([[0], np.cumsum(v.READOUTS[a.readout])])
    C = len(cuts) - 1
    split = np.load(v.DATA / a.species / "split.npy")
    rng = np.random.default_rng(a.seed)
    keep = np.sort(rng.choice(np.flatnonzero(split == v.SPLITS["test"]), a.limit or 1000, replace=False))
    sh = SubsetShowers(a.species, keep)
    sb = v.SingleBatches(sh)
    lines = [f"**Shapley values of the {a.readout} regression networks ({C} channels): {a.orders} antithetic orders against all "
             f"2^{C} coalitions, {len(keep):,} random {a.species} test showers**", "",
             "| task | median per shower: max \\|Δφ\\| / max \\|φ\\| | 95 % quantile | Pearson r of all φ | same top channel |", "|---|---|---|---|---|"]
    for task in ("energy", "angle"):
        net, _ = load_net(a.species, task, a.readout)
        ex, sa = [], []
        for s in range(0, len(keep), 64):
            tb = sb.batch(torch.arange(s, min(s + 64, len(keep)), device="cuda"), cuts)
            P = vs.slice_parts(net, tb, sb.pos)
            ex.append(vs.exact_shapley(net, P)[0].cpu().numpy())
            sa.append(vs.sampled_shapley(net, P, a.orders, a.seed + s)[0].cpu().numpy())
        ex, sa = np.concatenate(ex), np.concatenate(sa)
        scale = np.abs(ex).max(1)
        ok = scale > 0
        rel = np.abs(sa - ex).max(1)[ok] / scale[ok]
        top = np.mean(np.abs(ex).argmax(1)[ok] == np.abs(sa).argmax(1)[ok])
        r = np.corrcoef(ex.ravel(), sa.ravel())[0, 1]
        lines.append(f"| {task} | {np.median(rel):.4f} | {np.quantile(rel, 0.95):.4f} | {r:.5f} | {100 * top:.1f} % |")
        print(lines[-1], flush=True)
    out = v.RES / f"shapley_sampling_{a.species}_{a.readout}.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=("export", "verify", "sampling", "spotcheck"))
    ap.add_argument("--species", choices=tuple(v.PAIR_SET), required=True)
    ap.add_argument("--readout", choices=tuple(v.READOUTS), required=True)
    ap.add_argument("--split", default="test", choices=("test",))
    ap.add_argument("--limit", type=int, default=None, help="only the first N pairs (tests)")
    ap.add_argument("--orders", type=int, default=32, help="antithetic player orders of the sampled regression Shap-CAM")
    ap.add_argument("--exact", action="store_true", help="exact regression Shap-CAM (all 2^C coalitions) at any channel count")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    {"export": export, "verify": verify, "sampling": sampling, "spotcheck": spotcheck}[a.command](a)


if __name__ == "__main__":
    main()
