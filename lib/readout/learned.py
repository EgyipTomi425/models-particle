"""A longitudinal partition learned jointly with the segmentation network (particle issue #3).

The 13 channel widths are parameters, w_c = 1 + 47 softmax(theta)_c (every channel at least one layer, sum 60), with the
cuts a_c = w_1 + ... + w_c. Layer k (centre k + 0.5) belongs to channel c with the soft membership
    m_kc = sigmoid((k + 0.5 - a_c) / tau) - sigmoid((k + 0.5 - a_{c+1}) / tau),  a_0 = -inf, a_13 = +inf,
so sum_c m_kc = 1. Channel energies are E_c = sum_k m_kc E_k, and the network (net3) sees exactly the tokens it would
see for a hard partition, with the soft depth and width of each channel. The loss is the per-layer error the study is
evaluated with, written with the soft membership,
    per event: sum over towers t and layers k of (E_tk / E_tot) sum_c m_kc |p_tc - f_A,tk|   (better A/B orientation),
plus the channel-level cross-entropy that trains the network. The temperature tau falls geometrically during training
(the membership becomes hard), and the learned partition is the rounded cuts at the end.
"""

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .towers import LATTICE

L, C = 60, 13


class SoftPartition(nn.Module):
    def __init__(self, init_widths):
        super().__init__()
        w = np.asarray(init_widths, dtype=np.float64)
        share = np.clip((w - 1.0) / (L - C), 1e-3, None)
        self.theta = nn.Parameter(torch.tensor(np.log(share / share.sum()), dtype=torch.float32))

    def widths(self):
        return 1.0 + (L - C) * torch.softmax(self.theta, 0)

    def cuts(self):
        return torch.cumsum(self.widths(), 0)                   # a_1 ... a_13 (= 60)

    def membership(self, tau, straight_through=False):
        """(60, 13) layer-to-channel membership. straight_through: the hard membership of the rounded cuts in the
        forward pass, the gradient of the soft one in the backward pass (no blurring of the inputs by the temperature)."""
        a = self.cuts()[:-1]                                    # 12 internal cuts
        k = torch.arange(L, device=a.device, dtype=a.dtype)[:, None] + 0.5
        s = torch.sigmoid((k - a[None]) / tau)                  # (60, 12): layer k beyond cut c
        one, zero = torch.ones_like(s[:, :1]), torch.zeros_like(s[:, :1])
        m = torch.cat([one, s], 1) - torch.cat([s, zero], 1)    # rows sum to 1
        if not straight_through:
            return m
        hard = torch.zeros_like(m)
        cuts = self.hard_cuts()
        hard[torch.arange(L, device=m.device), torch.as_tensor(np.repeat(np.arange(C), np.diff(cuts)), device=m.device)] = 1.0
        return hard + m - m.detach()

    def widths_st(self, straight_through=False):
        w = self.widths()
        if not straight_through:
            return w
        hard = torch.as_tensor(np.diff(self.hard_cuts()), device=w.device, dtype=w.dtype)
        return hard + w - w.detach()

    def hard_cuts(self):
        a = np.rint(self.cuts().detach().cpu().numpy()).astype(np.int64)
        cuts = np.concatenate([[0], a])
        for i in range(1, C + 1):                               # strictly increasing after rounding
            cuts[i] = max(cuts[i], cuts[i - 1] + 1)
        for i in range(C - 1, 0, -1):
            cuts[i] = min(cuts[i], cuts[i + 1] - 1)
        cuts[C] = L
        return cuts


def soft_batch(b, ix, iy, k, ea, eb, B, part, tau, straight_through=False):
    """Tokens of all (tower, channel) pairs with energy, and the dense per-layer truth for the loss."""
    dev = b.device
    tkey = (b * LATTICE + ix) * LATTICE + iy
    ut, tower_of_row = torch.unique(tkey, sorted=True, return_inverse=True)
    n_t = ut.numel()
    EA = torch.zeros(n_t * L, dtype=torch.float64, device=dev).index_add_(0, tower_of_row * L + k, ea).view(n_t, L)
    EB = torch.zeros(n_t * L, dtype=torch.float64, device=dev).index_add_(0, tower_of_row * L + k, eb).view(n_t, L)
    m = part.membership(tau, straight_through)                  # (60, 13) float32, differentiable
    EAc, EBc = EA.float() @ m, EB.float() @ m                   # (n_t, 13) GeV
    Ec = EAc + EBc
    # a channel is a token when an occupied layer belongs to it (membership > 1e-3), as a hard partition defines it
    occ = (((EA + EB) > 0).float() @ m.detach()) > 1e-3
    t_idx, c_idx = torch.nonzero(occ, as_tuple=True)
    w = part.widths_st(straight_through)
    a = torch.cat([torch.zeros(1, device=dev), torch.cumsum(w, 0)])
    z_c = (a[:-1] + a[1:]) / 2 / L
    t_b = ut // (LATTICE * LATTICE)
    E_t = (EA + EB)
    E_tot = torch.zeros(B, dtype=torch.float64, device=dev).index_add_(0, t_b, E_t.sum(1))
    E_tok = Ec[t_idx, c_idx]
    return dict(
        B=B, C=C, n_towers=n_t, tower=t_idx, tower_b=t_b, tower_ix=(ut // LATTICE) % LATTICE, tower_iy=ut % LATTICE,
        E=E_tok * 1e3, dens=E_tok * 1e3 / w[c_idx], z=z_c[c_idx], w=w[c_idx] / L, tok_b=t_b[t_idx], tok_c=c_idx,
        target=(EAc[t_idx, c_idx] / E_tok).detach(), weight=(E_tok / E_tot[t_b[t_idx]].float()),
        m=m, EA=EA, EB=EB, E_tot=E_tot, occ=occ, t_idx=t_idx, c_idx=c_idx,
    )


def losses(logit, tb):
    """(channel cross-entropy, per-layer soft MAE), each the mean over events of the better orientation."""
    B, dev = tb["B"], logit.device
    b = tb["tok_b"]
    t, w = tb["target"], tb["weight"]
    l1 = F.binary_cross_entropy_with_logits(logit, t, reduction="none") * w
    l2 = F.binary_cross_entropy_with_logits(logit, 1.0 - t, reduction="none") * w
    bce = torch.minimum(torch.zeros(B, device=dev).index_add_(0, b, l1), torch.zeros(B, device=dev).index_add_(0, b, l2))
    n_t = tb["n_towers"]
    p = torch.full((n_t, C), 0.5, device=dev, dtype=torch.float32)
    p = p.index_put((tb["t_idx"], tb["c_idx"]), torch.sigmoid(logit.float()))
    E_tk = (tb["EA"] + tb["EB"]).float()                       # (n_t, 60)
    f = torch.where(E_tk > 0, tb["EA"].float() / E_tk.clamp_min(1e-30), torch.zeros_like(E_tk))
    m = tb["m"]                                                 # (60, 13)
    err = (p[:, None, :] - f[:, :, None]).abs()                 # (n_t, 60, 13)
    err_s = (1.0 - p[:, None, :] - f[:, :, None]).abs()
    wgt = (E_tk / tb["E_tot"].float()[tb["tower_b"]][:, None])[:, :, None] * m[None]
    tb_ = tb["tower_b"]
    mae = torch.zeros(B, device=dev).index_add_(0, tb_, (wgt * err).sum((1, 2)))
    mae_s = torch.zeros(B, device=dev).index_add_(0, tb_, (wgt * err_s).sum((1, 2)))
    return bce.mean(), torch.minimum(mae, mae_s).mean()


def train(model, part, store, ids, epochs=8, batch=32, lr=3e-4, lr_part=0.03, tau=(2.0, 0.05), lam=1.0, seed=0, log=print,
          straight_through=False):
    """Joint training; returns the history of the loss and of the hard partition per epoch."""
    g = torch.Generator(device=store.dev).manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(ids)
    steps = epochs * math.ceil(n / batch)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.3)
    opt_p = torch.optim.Adam(part.parameters(), lr=lr_part)
    hist, step = [], 0
    model.train()
    for ep in range(epochs):
        if hasattr(store, "resample"):
            store.resample(rng)
        t0 = time.time()
        tot = torch.zeros(2, device=store.dev)
        nb = 0
        perm = ids[torch.randperm(n, generator=g, device=store.dev)]
        for s in range(0, n, batch):
            tau_now = tau[0] * (tau[1] / tau[0]) ** (step / max(steps - 1, 1))
            rows = store.rows(perm[s:s + batch])
            tb = soft_batch(*rows, part, tau_now, straight_through)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit = model(tb, store.pos.float(), store.exists)
            bce, mae = losses(logit.float(), tb)
            loss = bce + lam * mae
            opt.zero_grad(set_to_none=True)
            opt_p.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt_p.step()
            sched.step()
            tot += torch.stack([bce.detach(), mae.detach()])
            nb += 1
            step += 1
        h = (tot / nb).tolist()
        cuts = part.hard_cuts()
        hist.append(dict(epoch=ep + 1, bce=h[0], mae_soft=h[1], tau=tau_now, widths=" ".join(map(str, np.diff(cuts))),
                         soft_widths=" ".join(f"{x:.2f}" for x in part.widths().detach().cpu().numpy())))
        log(f"    epoch {ep + 1}/{epochs}: bce {h[0]:.4f}, soft per-layer MAE {h[1]:.4f}, tau {tau_now:.3f}, "
            f"widths {hist[-1]['widths']} ({time.time() - t0:.0f} s)")
    model.eval()
    return hist
