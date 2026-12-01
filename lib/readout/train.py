"""Batches, loss, metrics and training of the readout segmentation network (particle issue #3).

All cells of a dataset stay on the GPU; a batch is assembled by index arithmetic and summed into the channels of any
partition on the GPU (no torch DataLoader, no copies back to the host during training).

Metrics per event, independent of the partition (A and B can be swapped as a whole; the better orientation is taken):
- per-layer MAE: sum over the cells of (E_cell / E_tot) |p(channel of the cell) - f_A(cell)|, i.e. the prediction for a
  channel is applied to every cell of that channel; it includes the mixing a coarser partition causes;
- channel MAE: the same at the channel level, sum over channels of (E_c / E_tot) |p_c - f_A,c|;
- E_A error: sum_c p_c E_c / E_A - 1, the reconstructed energy of shower A.
The per-layer MAE of the perfect channel-level prediction p_c = f_A,c is reported as the floor of each partition.
"""

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from .towers import LATTICE

N_LAYERS = 60


class CellStore:
    """All cells of a combined dataset on the device."""

    def __init__(self, cells, device="cuda"):
        dev = torch.device(device)
        self.dev = dev
        self.ptr = torch.as_tensor(cells["ptr"], device=dev)
        self.ix = torch.as_tensor(cells["ix"].astype(np.int64), device=dev)
        self.iy = torch.as_tensor(cells["iy"].astype(np.int64), device=dev)
        self.k = torch.as_tensor(cells["k"].astype(np.int64), device=dev)
        self.ea = torch.as_tensor(cells["ea"], device=dev)
        self.eb = torch.as_tensor(cells["eb"], device=dev)
        self.pos = torch.as_tensor(cells["pos"] / 1000.0, device=dev)
        self.exists = torch.as_tensor(cells["exists"], device=dev)

    def rows(self, ids):
        """(batch index, ix, iy, layer, E_A, E_B, B) of all cells of the events `ids`."""
        b, idx = gather_rows(self.ptr, ids)
        return b, self.ix[idx], self.iy[idx], self.k[idx], self.ea[idx], self.eb[idx], len(ids)

    def batch(self, ids, cuts):
        """Tokens of the events `ids` (int64 tensor) for the partition `cuts` (array 0 = a_0 < ... < a_C = 60)."""
        return tokens(*self.rows(ids), cuts, threshold=getattr(self, "threshold", 0.0))


def gather_rows(ptr, ids):
    """(batch index, row index) of all CSR rows of the entries `ids`."""
    start, stop = ptr[ids], ptr[ids + 1]
    cnt = stop - start
    dev = ptr.device
    b = torch.repeat_interleave(torch.arange(len(ids), device=dev), cnt)
    idx = (torch.repeat_interleave(start, cnt) + torch.arange(int(cnt.sum()), device=dev)
           - torch.repeat_interleave(cnt.cumsum(0) - cnt, cnt))
    return b, idx


def tokens(b, ix, iy, k, ea_rows, eb_rows, B, cuts, threshold=0.0):
    """Token batch from cell rows (batch index, lattice position, layer, E_A, E_B in GeV) for the partition `cuts`.

    Rows of the same (event, tower, channel) are summed into one token. The cell-level fields (cell_*) keep the rows as
    given: merged A+B cells for the combined datasets, separate A and B rows for pairs built from showers.
    threshold (GeV): a readout cell (tower x channel) whose energy is below it is not read out; its rows are removed
    before anything else, E_tot is the energy read out, and tb["lost"] is the energy not read out per event.
    """
    dev = b.device
    cuts = np.asarray(cuts)
    C = len(cuts) - 1
    lut = torch.as_tensor(np.repeat(np.arange(C), np.diff(cuts)), device=dev)
    z_c = torch.as_tensor((cuts[:-1] + cuts[1:]) / 2.0 / N_LAYERS, device=dev, dtype=torch.float32)
    w_c = torch.as_tensor(np.diff(cuts).astype(np.float32), device=dev)
    key = ((b * LATTICE + ix) * LATTICE + iy) * C + lut[k]
    lost = torch.zeros(B, dtype=torch.float64, device=dev)
    if threshold > 0:
        _, inv0 = torch.unique(key, return_inverse=True)
        e_rows = ea_rows + eb_rows
        seen = (torch.zeros(int(inv0.max()) + 1, dtype=torch.float64, device=dev).index_add_(0, inv0, e_rows) >= threshold)[inv0]
        lost.index_add_(0, b[~seen], e_rows[~seen])
        b, ix, iy, k, ea_rows, eb_rows, key = (v[seen] for v in (b, ix, iy, k, ea_rows, eb_rows, key))
    ukey, inv = torch.unique(key, sorted=True, return_inverse=True)
    n_tok = ukey.numel()
    ea = torch.zeros(n_tok, dtype=torch.float64, device=dev).index_add_(0, inv, ea_rows)
    eb = torch.zeros(n_tok, dtype=torch.float64, device=dev).index_add_(0, inv, eb_rows)
    t_c = ukey % C
    ut, tower = torch.unique(ukey // C, sorted=True, return_inverse=True)
    t_b = ut // (LATTICE * LATTICE)
    E = ea + eb
    tok_b = t_b[tower]
    E_tot = torch.zeros(B, dtype=torch.float64, device=dev).index_add_(0, tok_b, E)
    cell_e = ea_rows + eb_rows
    return dict(
        B=B, C=C, n_towers=ut.numel(), tower=tower, tower_b=t_b, tower_ix=(ut // LATTICE) % LATTICE, tower_iy=ut % LATTICE,
        E=(E * 1e3).float(), dens=(E * 1e3 / w_c[t_c]).float(), z=z_c[t_c], w=w_c[t_c] / N_LAYERS,
        ea=ea, eb=eb, E64=E, tok_b=tok_b, tok_c=t_c, E_tot=E_tot, geo_c=torch.stack([z_c, w_c / N_LAYERS], 1),
        target=(ea / E).float(), weight=(E / E_tot[tok_b]).float(),
        cell_tok=inv, cell_b=b, cell_e=cell_e, cell_f=ea_rows / cell_e, lost=lost,
    )


def loss_fn(logit, tb):
    """Energy-weighted binary cross-entropy per event, minimum over swapping A and B, mean over events."""
    t, w, b = tb["target"], tb["weight"], tb["tok_b"]
    l1 = F.binary_cross_entropy_with_logits(logit, t, reduction="none") * w
    l2 = F.binary_cross_entropy_with_logits(logit, 1.0 - t, reduction="none") * w
    B = tb["B"]
    L1 = torch.zeros(B, device=logit.device).index_add_(0, b, l1)
    L2 = torch.zeros(B, device=logit.device).index_add_(0, b, l2)
    return torch.minimum(L1, L2).mean()


@torch.no_grad()
def event_metrics(p, tb):
    """Per-event metrics (numpy) for token probabilities p; orientation chosen per event by the per-layer MAE."""
    p = p.double()
    B = tb["B"]
    cb, ct = tb["cell_b"], tb["cell_tok"]
    w_cell = tb["cell_e"] / tb["E_tot"][cb]
    zero = lambda: torch.zeros(B, dtype=torch.float64, device=p.device)
    out = {}
    for name, q in (("p", p), ("swap", 1.0 - p)):
        out[name] = zero().index_add_(0, cb, w_cell * (q[ct] - tb["cell_f"]).abs())
    swap = out["swap"] < out["p"]
    tok_swap = swap[tb["tok_b"]]
    po = torch.where(tok_swap, 1.0 - p, p)
    f_tok = tb["ea"] / tb["E64"]
    w_tok = tb["E64"] / tb["E_tot"][tb["tok_b"]]
    ea_true = zero().index_add_(0, tb["tok_b"], tb["ea"])
    ea_hat = zero().index_add_(0, tb["tok_b"], po * tb["E64"])
    return dict(
        mae_layer=torch.minimum(out["p"], out["swap"]).cpu().numpy(),
        mae_channel=zero().index_add_(0, tb["tok_b"], w_tok * (po - f_tok).abs()).cpu().numpy(),
        ea_rel=(ea_hat / ea_true - 1.0).cpu().numpy(),
        floor_layer=zero().index_add_(0, cb, w_cell * (f_tok[ct] - tb["cell_f"]).abs()).cpu().numpy(),
        decisiveness=zero().index_add_(0, cb, w_cell * (2.0 * p[ct] - 1.0).abs()).cpu().numpy(),   # as readout13_frozen
        swapped=swap.cpu().numpy(),
        lost=(tb["lost"] / (tb["lost"] + tb["E_tot"]).clamp_min(1e-30)).cpu().numpy(),
    )


def random_widths(rng, C, alphas=(0.3, 1.0, 3.0, 10.0)):
    """Integer widths >= 1 summing to 60 from Dirichlet shares with a random concentration (from very uneven to even)."""
    a = alphas[rng.integers(len(alphas))]
    share = rng.dirichlet(np.full(C, a))
    extra = share * (N_LAYERS - C)
    w = np.floor(extra).astype(np.int64)
    w[np.argsort(-(extra - w))[: N_LAYERS - C - w.sum()]] += 1
    return 1 + w


def train(model, store, train_ids, sampler, epochs=8, batch=32, lr=3e-4, seed=0, log=print):
    """sampler(rng) -> cuts for one batch. Returns the per-epoch mean losses.

    lr: peak of the one-cycle schedule. With 1e-3, 13-channel runs collapsed to a constant output at the peak (the loss
    jumped from ~0.5 to ~0.64 in epochs 2-3, in bf16 and fp32 alike, independent of the energy unit); 3e-4 trained
    steadily (diagnostics of 2026-11-30).
    """
    g = torch.Generator(device=store.dev).manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(train_ids)
    steps = epochs * math.ceil(n / batch)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.3)
    pos, ex = store.pos.float(), store.exists
    hist = []
    model.train()
    for ep in range(epochs):
        if hasattr(store, "resample"):                             # new A+B pairs for every epoch
            store.resample(rng)
        t0, nb = time.time(), 0
        tot = torch.zeros((), device=store.dev)                    # summed on the device: no host sync per step
        perm = train_ids[torch.randperm(n, generator=g, device=store.dev)]
        for s in range(0, n, batch):
            tb = store.batch(perm[s:s + batch], sampler(rng))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit = model(tb, pos, ex)
            loss = loss_fn(logit.float(), tb)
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
def evaluate(model, store, ids, cuts, batch=64, amp=True):
    """Per-event metrics of the events `ids` under the partition `cuts` (dict of numpy arrays, in the order of ids).

    amp: bf16 autocast as in training. It is not deterministic: two runs differ by ~1e-3 per event (mean |diff| of the
    layer MAE, 2026-12-01), ~2e-5 on a 15k-event mean; amp=False evaluates in fp32."""
    pos, ex = store.pos.float(), store.exists
    parts = []
    for s in range(0, len(ids), batch):
        tb = store.batch(ids[s:s + batch], cuts)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logit = model(tb, pos, ex)
        parts.append(event_metrics(torch.sigmoid(logit.float()), tb))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
