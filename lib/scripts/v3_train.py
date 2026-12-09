"""v3 x-y networks (shared x-y filters), trained from scratch on the full 2M samples, one readout per model.

Tasks: seg = segmentation of same-species A+B pairs (XYClsZNet with cell positions and two-slot attention, "xyclsz3");
energy = incident momentum and angle = polar angle of single showers (XYClsZReg; perfect segmentation).
Readouts: 60 (the 60 layers), hw1 (3 2 2 2 2 3 3 3 8 8 8 8 8), epic7 (5 5 10 10 10 10 10), f7 (5 5 5 5 10 15 15).
Coordinates: absolute only. trans and local (lib/common/coords.py, robi/core.py) move every hit into the frame of its own
shower (its first-layer centroid; local also rotated by the true incident angle): segmentation inputs would then carry
the answer, angle inputs the target, so they are not realistic inputs.
Data: lib/cache/xy2m/<species> (xy2m_data.py: cells on the tower lattice; xy2m_split.py: the random event split of
issue #5, 17 500 / 3 750 / 3 750 per momentum bin, the same as in the pair sets) and lib/cache/pairs2m/pairs_<pp|pipi|ee>
(the issue #5 pairs). Everything stays on the GPU (no DataLoader): cells as int16 / int8 / float32, widened per batch.
Schedule (per step; AdamW, weight decay 1e-4, gradient clip 1, bf16 autocast): warm-up to the peak over the first
2 % of the steps, the peak to the end of epoch 1, cosine to 10 % of the peak by the end of epoch E - 2, then linear from
10 % to 1 % over the last two epochs (fine-tuning).

    python lib/scripts/v3_train.py --task seg --species proton --readout hw1 [--epochs 5] [--batch 128] [--lr 3e-4]
    python lib/scripts/v3_train.py --task energy --species proton --readout 60 --eval-only --split test
    python lib/scripts/v3_train.py --task seg --species proton --readout 60 --pilot 300 --batch 128   (speed only)
Output: lib/cache/v3/<species>/<task>_<readout>.pt + .json; lib/readout/results/v3/<species>/<task>_<readout>_<split>.npz
"""

import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")       # lets --eval-only run with deterministic GPU algorithms

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lib.readout import train as tr  # noqa: E402
from lib.readout.xyclsz import XYClsZNet, XYClsZReg  # noqa: E402

LIB = Path(__file__).resolve().parents[1]
DATA = LIB / "cache" / "xy2m"
PAIRS = LIB / "cache" / "pairs2m"
CK = LIB / "cache" / "v3"
RES = LIB / "readout" / "results" / "v3"
READOUTS = {"60": [1] * 60, "hw1": [3, 2, 2, 2, 2, 3, 3, 3, 8, 8, 8, 8, 8], "epic7": [5, 5, 10, 10, 10, 10, 10],
            "f7": [5, 5, 5, 5, 10, 15, 15]}
PAIR_SET = {"proton": "pp", "pion": "pipi", "electron": "ee"}
SPLITS = {"train": 0, "val": 1, "test": 2}


def log(t0, msg):
    print(f"[{time.time() - t0:7.1f} s] {msg}", flush=True)


class Showers:
    """All showers of a species on the GPU in compact types; rows(ids) widens only the rows of a batch."""

    def __init__(self, species, dev="cuda"):
        d = DATA / species
        self.dev = torch.device(dev)
        self.ptr = torch.as_tensor(np.load(d / "ptr.npy"), device=self.dev)
        self.ix = torch.as_tensor(np.load(d / "ix.npy"), device=self.dev)
        self.iy = torch.as_tensor(np.load(d / "iy.npy"), device=self.dev)
        self.k = torch.as_tensor(np.load(d / "k.npy"), device=self.dev)
        self.e = torch.as_tensor(np.load(d / "e.npy"), device=self.dev)
        self.pos = torch.as_tensor(np.load(d / "pos.npy") / 1000.0, device=self.dev).float()     # m
        self.exists = torch.as_tensor(np.load(d / "exists.npy"), device=self.dev)
        self.event = np.load(d / "event_number.npy")
        self.split = np.load(d / "split.npy")
        self.momentum, self.theta = np.load(d / "momentum.npy"), np.load(d / "theta.npy")
        self.bin = np.load(d / "bin.npy")

    def rows(self, ids):
        b, idx = tr.gather_rows(self.ptr, ids)
        return b, self.ix[idx].long(), self.iy[idx].long(), self.k[idx].long(), self.e[idx].double()

    def index_of(self, event_numbers):
        pos = np.searchsorted(self.event, event_numbers)
        if not np.array_equal(self.event[np.clip(pos, 0, len(self.event) - 1)], event_numbers):
            raise ValueError("an event of the pair table is not among the showers")
        return pos


class PairBatches:
    """A+B pairs (shower indices) of a Showers store: tokens as lib/readout/showers.PairStore.batch builds them."""

    def __init__(self, showers, pairs):
        self.s, self.dev = showers, showers.dev
        self.pairs = torch.as_tensor(pairs, device=self.dev).long()
        self.pos, self.exists = showers.pos, showers.exists

    def batch(self, ids, cuts, merge=False):
        p = self.pairs[ids]
        ba, ia, iya, ka, ea_ = self.s.rows(p[:, 0])
        bb, ib, iyb, kb, eb_ = self.s.rows(p[:, 1])
        b, ix, iy, k = torch.cat([ba, bb]), torch.cat([ia, ib]), torch.cat([iya, iyb]), torch.cat([ka, kb])
        ea = torch.cat([ea_, torch.zeros_like(eb_)])
        eb = torch.cat([torch.zeros_like(ea_), eb_])
        if merge:                       # rows of the same cell summed, as a readout sees them (evaluation)
            key = ((b * 128 + ix) * 128 + iy) * 64 + k
            u, inv = torch.unique(key, return_inverse=True)
            ea = torch.zeros(len(u), dtype=ea.dtype, device=self.dev).index_add_(0, inv, ea)
            eb = torch.zeros(len(u), dtype=eb.dtype, device=self.dev).index_add_(0, inv, eb)
            b, ix, iy, k = u // (128 * 128 * 64), (u // (128 * 64)) % 128, (u // 64) % 128, u % 64
        return tr.tokens(b, ix, iy, k, ea, eb, len(ids), cuts)


class SingleBatches:
    def __init__(self, showers):
        self.s, self.pos, self.exists = showers, showers.pos, showers.exists

    def batch(self, ids, cuts):
        b, ix, iy, k, e = self.s.rows(ids)
        return tr.tokens(b, ix, iy, k, e, torch.zeros_like(e), len(ids), cuts)


def reg_loss(task, out, y):
    """As arch_single.py: Huber on log p (energy) or on the angle error in units of 10 mrad."""
    if task == "energy":
        return F.smooth_l1_loss(out, y, beta=0.1)
    return F.smooth_l1_loss((out - y) / 0.01, torch.zeros_like(y), beta=0.2)


def lr_factor(step, steps_per_epoch, epochs):
    total = steps_per_epoch * epochs
    warm = max(1, int(0.02 * total))
    if step < warm:
        return (step + 1) / warm
    if step < steps_per_epoch or epochs < 3:
        return 1.0
    end_cos = steps_per_epoch * max(1, epochs - 2)
    if step < end_cos:
        u = (step - steps_per_epoch) / max(1, end_cos - steps_per_epoch)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * u))
    u = (step - end_cos) / max(1, total - end_cos)
    return 0.1 - 0.09 * u


def make_model(task, C):
    if task == "seg":
        return XYClsZNet(d=96, z_layers=4, pos=True, slots=True).cuda()
    return XYClsZReg(task).cuda()


def train(model, task, batches, ids, y, cuts, epochs, batch, lr, seed, t0, val_fn=None, pilot=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    n = len(ids)
    spe = math.ceil(n / batch)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, spe, epochs))
    pos, ex = batches.pos, batches.exists
    hist, step = [], 0
    model.train()
    for ep in range(epochs):
        te, nb = time.time(), 0
        tot = torch.zeros((), device="cuda")
        perm = ids[torch.randperm(n, generator=g, device="cuda")]
        for s in range(0, n, batch):
            sel = perm[s:s + batch]
            tb = batches.batch(sel, cuts)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(tb, pos, ex)
            loss = tr.loss_fn(out.float(), tb) if task == "seg" else reg_loss(task, out.float(), y[sel])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.detach()
            nb += 1
            step += 1
            if pilot and step == 20:
                torch.cuda.synchronize()
                tp = time.time()
            if pilot and step == pilot:
                torch.cuda.synchronize()
                dt = time.time() - tp
                model.eval()
                return dict(samples_per_s=(pilot - 20) * batch / dt, mem_gb=torch.cuda.max_memory_allocated() / 1e9,
                            loss=float(tot) / nb)
            if step % 2000 == 0:
                log(t0, f"    step {step}/{spe * epochs}: loss {float(tot) / nb:.5f}, lr {sched.get_last_lr()[0]:.2e}")
        h = dict(epoch=ep + 1, loss=float(tot) / nb, seconds=time.time() - te)
        if val_fn is not None:
            model.eval()
            h.update(val_fn())
            model.train()
        hist.append(h)
        log(t0, f"  epoch {ep + 1}/{epochs}: {h}")
    model.eval()
    return hist


@torch.no_grad()
def eval_seg(model, pb, ids, cuts, batch=64, amp=True):
    """Per-event metrics (train.event_metrics on merged cells) plus: does A share a tower with B (shared_tower).
    amp=False: fp32 inference (the final scoring; with bf16 the per-pair results change between runs)."""
    pos, ex = pb.pos, pb.exists
    parts, shared = [], []
    for s in range(0, len(ids), batch):
        sel = ids[s:s + batch]
        tb = pb.batch(sel, cuts, merge=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logit = model(tb, pos, ex)
        parts.append(tr.event_metrics(torch.sigmoid(logit.float()), tb))
        tw = tb["tower"]
        nt = int(tw.max()) + 1
        a = torch.zeros(nt, dtype=torch.float64, device="cuda").index_add_(0, tw, tb["ea"])
        b = torch.zeros(nt, dtype=torch.float64, device="cuda").index_add_(0, tw, tb["eb"])
        both = ((a > 0) & (b > 0)).float()
        shared.append((torch.zeros(len(sel), device="cuda").index_add_(0, tb["tower_b"], both) > 0).cpu().numpy())
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    out["shared_tower"] = np.concatenate(shared)
    return out


@torch.no_grad()
def predict_reg(model, sb, ids, cuts, batch=512, amp=True):
    """Network outputs for ids; amp=False: fp32 inference (the final scoring)."""
    out = []
    for s in range(0, len(ids), batch):
        tb = sb.batch(ids[s:s + batch], cuts)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out.append(model(tb, sb.pos).float())
    return torch.cat(out).cpu().numpy().astype(np.float64)


def sigma68(x):
    q16, q84 = np.quantile(x, [0.16, 0.84])
    return (q84 - q16) / 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", choices=("seg", "energy", "angle"), required=True)
    ap.add_argument("--species", choices=tuple(PAIR_SET), required=True)
    ap.add_argument("--readout", choices=tuple(READOUTS), required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="at most this many training samples (tests)")
    ap.add_argument("--val-limit", type=int, default=20000)
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--split", choices=("val", "test"), default="val", help="final scoring split")
    ap.add_argument("--pilot", type=int, default=0, help="time this many training steps and stop")
    ap.add_argument("--suffix", default="", help="appended to the checkpoint and result names (checks)")
    a = ap.parse_args()
    t0 = time.time()
    if a.eval_only:     # the final scoring: fp32 and deterministic GPU algorithms, so every per-event result is reproducible
        torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(1000 + a.seed)
    widths = READOUTS[a.readout]
    cuts = np.concatenate([[0], np.cumsum(widths)])
    name = f"{a.task}_{a.readout}{a.suffix}"
    sh = Showers(a.species)
    log(t0, f"{a.species}: {len(sh.event):,} showers, {int(sh.ptr[-1]):,} cells on the device")
    model = make_model(a.task, len(widths))
    n_par = sum(q.numel() for q in model.parameters())
    ck = CK / a.species / f"{name}.pt"
    ck.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(77)
    if a.task == "seg":
        tab = pq.read_table(PAIRS / f"pairs_{PAIR_SET[a.species]}" / "part-00000.parquet").to_pandas()
        pairs = np.stack([sh.index_of(tab.event_a.to_numpy()), sh.index_of(tab.event_b.to_numpy())], 1)
        split = tab.split.map(SPLITS).to_numpy()
        if np.any(sh.split[pairs[:, 0]] != split) or np.any(sh.split[pairs[:, 1]] != split):
            raise ValueError("a pair across two sets")
        pb = PairBatches(sh, pairs)
        tr_ids = np.flatnonzero(split == 0)
        va_ids = np.flatnonzero(split == 1)
        batches, y = pb, None
    else:
        sb = SingleBatches(sh)
        tr_ids = np.flatnonzero(sh.split == 0)
        va_ids = np.flatnonzero(sh.split == 1)
        target = np.log(sh.momentum) if a.task == "energy" else sh.theta
        y = torch.as_tensor(target, dtype=torch.float32, device="cuda")
        batches = sb
    if a.limit:
        tr_ids = np.sort(rng.choice(tr_ids, min(a.limit, len(tr_ids)), replace=False))
    va_sub = np.sort(rng.choice(va_ids, min(a.val_limit, len(va_ids)), replace=False))

    def val_fn():
        ids_t = torch.as_tensor(va_sub, device="cuda")
        if a.task == "seg":
            m = eval_seg(model, pb, ids_t, cuts)
            return dict(val_mae_w60=float(np.mean(m["mae_layer"])))
        out = predict_reg(model, sb, ids_t, cuts)
        err = np.exp(out) / sh.momentum[va_sub] - 1 if a.task == "energy" else (out - sh.theta[va_sub]) * 1e3
        return dict(val_sigma68=float(sigma68(err)), val_median=float(np.median(err)))

    log(t0, f"{name}: {n_par:,} parameters; {len(tr_ids):,} train / {len(va_ids):,} val samples; batch {a.batch}, peak lr {a.lr}, "
            f"{a.epochs} epochs; readout {' '.join(map(str, widths))}")
    ids_dev = torch.as_tensor(tr_ids, device="cuda")
    if a.pilot:
        r = train(model, a.task, batches, ids_dev, y, cuts, 1, a.batch, a.lr, a.seed, t0, pilot=a.pilot)
        log(t0, f"PILOT {a.species} {name} batch {a.batch}: {r['samples_per_s']:.0f} samples/s, peak memory {r['mem_gb']:.1f} GB, "
                f"loss {r['loss']:.4f}; one epoch of {len(tr_ids):,} = {len(tr_ids) / r['samples_per_s'] / 60:.1f} min")
        return
    if a.eval_only:
        model.load_state_dict(torch.load(ck, map_location="cuda"))
    else:
        hist = train(model, a.task, batches, ids_dev, y, cuts, a.epochs, a.batch, a.lr, a.seed, t0, val_fn=val_fn)
        torch.save(model.state_dict(), ck)
        ck.with_suffix(".json").write_text(json.dumps(dict(
            task=a.task, species=a.species, readout=a.readout, widths=widths, epochs=a.epochs, batch=a.batch, lr=a.lr,
            seed=a.seed, train_samples=len(tr_ids), parameters=n_par, history=hist, seconds=time.time() - t0,
            schedule="warm-up 2 %, peak to the end of epoch 1, cosine to 10 % by epoch E-2, linear 10 % -> 1 % over the last 2",
            coordinates="absolute")))
        log(t0, f"trained -> {ck}")
    # final scoring
    model.eval()
    ev_ids = np.flatnonzero((split if a.task == "seg" else sh.split) == SPLITS[a.split])
    out_dir = RES / a.species
    out_dir.mkdir(parents=True, exist_ok=True)
    ids_t = torch.as_tensor(ev_ids, device="cuda")
    if a.task == "seg":
        m = eval_seg(model, pb, ids_t, cuts, amp=False)
        np.savez(out_dir / f"{name}_{a.split}.npz", pair=tab.pair.to_numpy()[ev_ids], overlap=tab.overlap.to_numpy()[ev_ids],
                 bin_a=tab.bin_a.to_numpy()[ev_ids], bin_b=tab.bin_b.to_numpy()[ev_ids], **m)
        ea = m["ea_rel"][m["shared_tower"]]
        log(t0, f"{a.split}: {len(ev_ids):,} pairs, MAE_w60 {np.mean(m['mae_layer']):.4f}, MAE_w {np.mean(m['mae_channel']):.4f}, "
                f"median |E_A rel| (shared tower) {np.median(np.abs(ea)):.4f}")
    else:
        out = predict_reg(model, sb, ids_t, cuts, amp=False)
        truth = sh.momentum[ev_ids] if a.task == "energy" else sh.theta[ev_ids]
        err = np.exp(out) / truth - 1 if a.task == "energy" else (out - truth) * 1e3
        np.savez(out_dir / f"{name}_{a.split}.npz", event_number=sh.event[ev_ids], out=out, truth=truth, err=err,
                 momentum=sh.momentum[ev_ids], bin=sh.bin[ev_ids])
        log(t0, f"{a.split}: {len(ev_ids):,} showers, sigma68 {sigma68(err):.5g} ({'relative' if a.task == 'energy' else 'mrad'}), "
                f"median {np.median(err):+.4g}")


if __name__ == "__main__":
    main()
