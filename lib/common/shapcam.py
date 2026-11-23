"""Shap-CAM (Zheng et al., ECCV 2022, arXiv:2208.03608) helpers shared by the models."""

import numpy as np
import torch


def occupied_players(occ_flat):
    """Occupied voxels of each event as Shap-CAM players, padded to the batch maximum."""
    n = occ_flat.sum(dim=1)
    n_max = max(int(n.max().item()), 1)
    _, vox = torch.sort((~occ_flat).to(torch.uint8), dim=1, stable=True)
    vox = vox[:, :n_max]
    valid = torch.arange(n_max, device=occ_flat.device)[None, :] < n[:, None]
    return vox, valid, n


@torch.no_grad()
def shapley_permutation_sampling(value_fn, n_players, n_permutations, generator, chunk_size):
    """
    Monte-Carlo Shapley values over antithetic pairs of player orders.

    value_fn(b_idx, coalition) returns the worth of each coalition. Returns
    (phi, f_empty, f_full, rel_mc_err); sum(phi) == f_full - f_empty exactly.
    """
    device = n_players.device
    b_count = n_players.numel()
    n_max = max(int(n_players.max().item()), 1)
    valid = torch.arange(n_max, device=device)[None, :] < n_players[:, None]

    half = int(n_permutations) // 2
    keys = torch.rand((b_count, half, n_max), generator=generator, device=device)
    keys = keys.masked_fill(~valid[:, None, :], 2.0)
    rank = keys.argsort(dim=2).argsort(dim=2)
    rank_rev = torch.where(valid[:, None, :], n_players[:, None, None] - 1 - rank, rank)
    rank = torch.cat((rank, rank_rev), dim=1)
    n_orders = rank.shape[1]

    prefix_ok = torch.arange(n_max + 1, device=device)[None, :] <= n_players[:, None]
    b_idx, p_idx, k_idx = (
        prefix_ok[:, None, :].expand(b_count, n_orders, n_max + 1).nonzero(as_tuple=True)
    )

    worth = torch.zeros((b_count, n_orders, n_max + 1), dtype=torch.float64, device=device)
    for s in range(0, b_idx.numel(), chunk_size):
        b = b_idx[s : s + chunk_size]
        p = p_idx[s : s + chunk_size]
        k = k_idx[s : s + chunk_size]
        worth[b, p, k] = value_fn(b, rank[b, p] < k[:, None]).double()

    marginal = worth.gather(2, rank + 1) - worth.gather(2, rank)
    marginal = marginal.masked_fill(~valid[:, None, :], 0.0)
    phi = marginal.mean(dim=1)

    q = half // 2
    first = torch.zeros(n_orders, dtype=torch.bool, device=device)
    first[:q] = True
    first[half : half + q] = True
    rel_mc_err = (marginal[:, first].mean(dim=1) - marginal[:, ~first].mean(dim=1)).norm(dim=1) / (
        2.0 * phi.norm(dim=1).clamp_min(1e-30)
    )

    f_empty = worth[:, 0, 0]
    f_full = worth[torch.arange(b_count, device=device), 0, n_players]
    return phi, f_empty, f_full, rel_mc_err


def normalize_signed(v):
    flat = v.flatten(1)
    vmax = flat.abs().amax(dim=1, keepdim=True).clamp_min(1e-30)
    return (flat / vmax).reshape_as(v)


def spearman(a, b):
    ra = np.empty(a.size)
    rb = np.empty(b.size)
    ra[np.argsort(a, kind="stable")] = np.arange(a.size)
    rb[np.argsort(b, kind="stable")] = np.arange(b.size)
    return float(np.corrcoef(ra, rb)[0, 1])


def budgeted_permutations(n_players, n_permutations, eval_budget, minimum=8):
    """Orders for this batch so that orders x (mean players + 1) stays within eval_budget.

    The cost of permutation sampling grows with the number of occupied voxels; in the
    translated and local frames a shower covers ~6x more voxels than in the detector frame.
    """
    if not eval_budget:
        return int(n_permutations)
    per_order = float(n_players.float().mean()) + 1.0
    n = int(min(n_permutations, max(minimum, eval_budget // per_order)))
    return n - n % 4
