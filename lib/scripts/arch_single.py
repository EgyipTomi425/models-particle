"""Momentum or polar angle of single showers with the x-y -> CLS -> z network (XYClsZReg in readout/xyclsz.py) on one
fixed partition: the counterpart of the old energy and angle models, which see every shower alone (perfect
segmentation).

Data as the retrained old models (retrain_old_models.py, layout "separate"): the A and B showers of the train pairs of
the pair set (140,000 particles; some showers are in two pairs). Evaluation on the A and B showers of the val_opt or
test pairs, ordered as readout13_frozen.py's per_particle.npz (pair, then A before B) and with the same truth (momentum
from pairs.csv, theta from the shower store), so the errors pair up with the old models' particle by particle.
Training: AdamW (weight decay 1e-4), one-cycle learning rate, bf16 autocast, gradient clipping at 1, batches of 64
showers built on the GPU (no DataLoader). Loss: energy Huber(log p_hat - log p, beta 0.1); angle Huber((theta_hat -
theta) / 0.01 rad, beta 0.2), the old angle model's ANGLE_LOSS_UNIT and HUBER_BETA.

    python lib/scripts/arch_single.py --task energy --fixed 3,2,2,2,2,3,3,3,8,8,8,8,8 --label "hw best #1" \\
        --name xyreg_energy_hw_best_1_seed0
    # 4 more epochs with per-channel filters, started from the shared-filter model above (same output at the start):
    python lib/scripts/arch_single.py ... --from-shared lib/cache/arch/pp_k0.2/xyreg_energy_hw_best_1_seed0.pt \\
        --epochs 4 --lr 1e-4 --name xyreg4_energy_hw_best_1_seed0_cont4
    python lib/scripts/arch_single.py ... --eval-only --split test [--per-channel]
Output: lib/cache/arch/<set>/<name>.pt (+ .json); lib/readout/results/readout13/<set>/arch_<name>_<split>/per_particle.npz
and models.csv (sigma68 = (q84 - q16) / 2 of the relative momentum error, or of the theta error in mrad).
"""

import os

os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lib.readout import train as tr  # noqa: E402
from lib.readout.xyclsz import XYClsZReg, per_channel_from_shared  # noqa: E402

LIB = Path(__file__).resolve().parents[1]
RES = LIB / "readout" / "results" / "readout13"


def log(t0, msg):
    print(f"[{time.time() - t0:7.1f} s] {msg}", flush=True)


class ShowerStore:
    """The cells of the given showers on the GPU; batch(ids, cuts) is the token batch of the showers `ids` (local
    indices), every shower its own event."""

    def __init__(self, keep, showers):
        d = np.load(LIB / "cache" / f"readout_single_proton_k{keep}.npz")
        ptr = d["ptr"]
        used = np.unique(showers)
        n = np.diff(ptr)[used]
        rows = np.repeat(ptr[used], n) + (np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n))
        self.local = np.full(len(ptr) - 1, -1, dtype=np.int64)
        self.local[used] = np.arange(len(used))
        dev = torch.device("cuda")
        self.ptr = torch.as_tensor(np.concatenate([[0], np.cumsum(n)]), device=dev)
        # kept in the store's own compact types (int16, int16, int8, float32: 9 bytes per cell), widened per batch
        self.ix, self.iy, self.k, self.e = (torch.as_tensor(d[c][rows], device=dev) for c in ("ix", "iy", "k", "e"))
        self.pos = torch.as_tensor(d["pos"] / 1000.0, device=dev).float()        # tower centres (m)
        self.momentum, self.theta = d["momentum"], d["theta"]                    # by store index
        self.n_showers, self.n_cells = len(used), int(n.sum())

    def batch(self, ids, cuts):
        b, idx = tr.gather_rows(self.ptr, ids)
        e = self.e[idx].double()
        return tr.tokens(b, self.ix[idx].long(), self.iy[idx].long(), self.k[idx].long(), e, torch.zeros_like(e), len(ids), cuts)


def loss_fn(task, out, y):
    """y: log p (energy) or theta in rad (angle)."""
    if task == "energy":
        return F.smooth_l1_loss(out, y, beta=0.1)
    return F.smooth_l1_loss((out - y) / 0.01, torch.zeros_like(y), beta=0.2)


def train(model, store, ids, y, cuts, task, epochs, batch, lr, seed, log):
    """Returns the per-epoch mean losses. ids: local shower indices (one per training particle), y: their targets."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    n = len(ids)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * math.ceil(n / batch), pct_start=0.3)
    hist = []
    model.train()
    for ep in range(epochs):
        t0, nb = time.time(), 0
        tot = torch.zeros((), device="cuda")
        perm = torch.randperm(n, generator=g, device="cuda")
        for s in range(0, n, batch):
            sel = perm[s:s + batch]
            tb = store.batch(ids[sel], cuts)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(tb, store.pos)
            loss = loss_fn(task, out.float(), y[sel])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.detach()
            nb += 1
        hist.append(float(tot) / nb)
        log(f"    epoch {ep + 1}/{epochs}: loss {hist[-1]:.5f} ({time.time() - t0:.0f} s)")
    model.eval()
    return hist


@torch.no_grad()
def predict(model, store, ids, cuts, amp, batch=256):
    out = []
    for s in range(0, len(ids), batch):
        tb = store.batch(ids[s:s + batch], cuts)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out.append(model(tb, store.pos).float())
    return torch.cat(out).cpu().numpy().astype(np.float64)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", default="pp_k0.2")
    ap.add_argument("--keep", default="0.2")
    ap.add_argument("--task", choices=("energy", "angle"), required=True)
    ap.add_argument("--fixed", required=True, help="comma-separated widths of the partition, or 'identity' (60 layers)")
    ap.add_argument("--label", required=True, help="partition label in the output keys, e.g. 'hw best #1'")
    ap.add_argument("--per-channel", action="store_true", help="per-channel x-y filters (with --init or for --eval-only)")
    ap.add_argument("--from-shared", default=None,
                    help="start with per-channel filters from this shared-filter state dict (per_channel_from_shared)")
    ap.add_argument("--init", default=None, help="start from this state dict (same kind of model)")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="at most this many pairs per split (tests)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", choices=("val", "test"), default="val", help="evaluation split (test: the final check only)")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--fp32-eval", action="store_true", help="evaluate without bf16 autocast")
    a = ap.parse_args()
    t0 = time.time()
    torch.manual_seed(1000 + a.seed)
    widths = [1] * 60 if a.fixed == "identity" else [int(w) for w in a.fixed.split(",")]
    if sum(widths) != 60:
        raise ValueError("the widths must sum to 60")
    cuts = np.concatenate([[0], np.cumsum(widths)])
    C = len(widths)
    p = pd.read_csv(LIB / "cache" / "pairgen_out" / a.set / "pairs.csv")
    trp = p[p.split == "train"].iloc[:0 if a.eval_only else a.limit]
    evp = p[p.split == a.split].sort_values("pair").iloc[:a.limit]
    tr_sh = np.concatenate([trp.index_a.to_numpy(), trp.index_b.to_numpy()])
    ev_sh = np.stack([evp.index_a.to_numpy(), evp.index_b.to_numpy()], 1).reshape(-1)       # (pair, A), (pair, B), ...
    store = ShowerStore(a.keep, np.concatenate([tr_sh, ev_sh]))
    log(t0, f"{store.n_showers:,} showers, {store.n_cells:,} cells on the device; {len(tr_sh):,} train / {len(ev_sh):,} "
            f"{a.split} particles; {a.task}, {a.label}: {' '.join(map(str, widths)) if C < 60 else '60 x 1'}")
    ck = LIB / "cache" / "arch" / a.set / f"{a.name}.pt"
    ck.parent.mkdir(parents=True, exist_ok=True)
    if a.from_shared:
        shared = XYClsZReg(a.task).cuda()
        shared.load_state_dict(torch.load(a.from_shared, map_location="cuda"))
        model = per_channel_from_shared(shared, cuts)
        del shared
        log(t0, f"per-channel filters started from {a.from_shared}")
    else:
        model = XYClsZReg(a.task, per_channel=C if a.per_channel else None).cuda()
    log(t0, f"XYClsZReg ({'per-channel' if model.per_channel else 'shared'} filters): "
            f"{sum(q.numel() for q in model.parameters()):,} parameters")
    if a.eval_only:
        model.load_state_dict(torch.load(ck, map_location="cuda"))
    else:
        if a.init:
            model.load_state_dict(torch.load(a.init, map_location="cuda"))
            log(t0, f"initialised from {a.init}")
        ids = torch.as_tensor(store.local[tr_sh], device="cuda")
        target = np.log(store.momentum[tr_sh]) if a.task == "energy" else store.theta[tr_sh]
        y = torch.as_tensor(target, dtype=torch.float32, device="cuda")
        hist = train(model, store, ids, y, cuts, a.task, a.epochs, a.batch, a.lr, a.seed, lambda m: log(t0, m))
        torch.save(model.state_dict(), ck)
        ck.with_suffix(".json").write_text(json.dumps(dict(
            history=hist, task=a.task, widths=widths, label=a.label, per_channel=bool(model.per_channel), epochs=a.epochs,
            lr=a.lr, batch=a.batch, init=a.init, from_shared=a.from_shared, train_particles=len(tr_sh), seed=a.seed,
            parameters=sum(q.numel() for q in model.parameters()), seconds=time.time() - t0)))
        log(t0, f"trained -> {ck}")
    model.eval()
    out = predict(model, store, torch.as_tensor(store.local[ev_sh], device="cuda"), cuts, amp=not a.fp32_eval)
    if a.task == "energy":
        truth = np.stack([evp.momentum_a.to_numpy(), evp.momentum_b.to_numpy()], 1).reshape(-1)    # as the old models
        err = np.exp(out) / truth - 1
    else:
        truth = store.theta[ev_sh]
        err = (out - truth) * 1e3
    key = f"{a.task}_xy"
    res = RES / a.set / f"arch_{a.name}_{a.split}"
    res.mkdir(parents=True, exist_ok=True)
    np.savez(res / "per_particle.npz", **{f"{a.label}|{key}|seed{a.seed}|err": err, f"{key}|event": np.repeat(evp.pair.to_numpy(), 2),
                                          f"{key}|is_b": np.tile([False, True], len(evp)), f"{key}|truth": truth})
    q16, q50, q84 = np.quantile(err, [0.16, 0.5, 0.84])
    row = dict(partition=a.label, widths=" ".join(map(str, widths)), model=key, seed=a.seed, per_channel=bool(model.per_channel),
               sigma68=(q84 - q16) / 2, median=q50, mean=float(err.mean()), mean_abs=float(np.abs(err).mean()))
    if a.task == "energy":
        for lo, hi in ((0, 10), (10, 40), (40, 80.01)):
            sel = (truth >= lo) & (truth < hi)
            b16, b84 = np.quantile(err[sel], [0.16, 0.84])
            row[f"sigma68_p{lo}_{hi:g}"] = (b84 - b16) / 2
    pd.DataFrame([row]).to_csv(res / "models.csv", index=False, float_format="%.6g")
    log(t0, f"{a.split}: sigma68 {row['sigma68']:.4g} ({'relative' if a.task == 'energy' else 'mrad'}), median {q50:+.4g} -> {res}")


if __name__ == "__main__":
    main()
