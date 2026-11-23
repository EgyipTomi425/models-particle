"""Training loss."""

import torch
import torch.nn.functional as F

from . import config as cfg


def qasim_fraction_weight(target, energy, occ):
    e_a = (energy * target).clamp_min(0.0)
    e_b = (energy * (1.0 - target)).clamp_min(0.0)
    w = torch.sqrt(e_a + 1e-12) + torch.sqrt(e_b + 1e-12)
    mixedness = 4.0 * target * (1.0 - target)
    w = w * (1.0 + cfg.OVERLAP_WEIGHT * mixedness) * occ
    return w


def energy_balance_loss(pred, target, energy, occ):
    w = energy.clamp_min(0.0) * occ
    denom = w.flatten(1).sum(dim=1).clamp_min(1e-08)
    abs0 = torch.abs(pred - target)
    abs1 = torch.abs(1.0 - pred - target)
    e0 = (w * abs0).flatten(1).sum(dim=1) / denom
    e1 = (w * abs1).flatten(1).sum(dim=1) / denom
    return (e0, e1)


def spatial_consistency_loss(pred, target, energy, occ):
    occ = occ.clamp(0.0, 1.0)

    def one_orientation(p):
        total = None
        denom = None
        for axis in (2, 3, 4):
            if axis == 2:
                d_p = p[:, :, 1:, :, :] - p[:, :, :-1, :, :]
                d_t = target[:, :, 1:, :, :] - target[:, :, :-1, :, :]
                occ_a = occ[:, :, 1:, :, :]
                occ_b = occ[:, :, :-1, :, :]
                e_a = energy[:, :, 1:, :, :]
                e_b = energy[:, :, :-1, :, :]
            elif axis == 3:
                d_p = p[:, :, :, 1:, :] - p[:, :, :, :-1, :]
                d_t = target[:, :, :, 1:, :] - target[:, :, :, :-1, :]
                occ_a = occ[:, :, :, 1:, :]
                occ_b = occ[:, :, :, :-1, :]
                e_a = energy[:, :, :, 1:, :]
                e_b = energy[:, :, :, :-1, :]
            else:
                d_p = p[:, :, :, :, 1:] - p[:, :, :, :, :-1]
                d_t = target[:, :, :, :, 1:] - target[:, :, :, :, :-1]
                occ_a = occ[:, :, :, :, 1:]
                occ_b = occ[:, :, :, :, :-1]
                e_a = energy[:, :, :, :, 1:]
                e_b = energy[:, :, :, :, :-1]
            pair_occ = occ_a * occ_b
            pair_w = pair_occ * torch.sqrt(torch.clamp_min(torch.minimum(e_a, e_b), 0.0) + 1e-12)
            edge_err = torch.abs(d_p - d_t)
            term = (pair_w * edge_err).flatten(1).sum(dim=1)
            dsum = pair_w.flatten(1).sum(dim=1)
            total = term if total is None else total + term
            denom = dsum if denom is None else denom + dsum
        return total / denom.clamp_min(1e-08)

    loss0 = one_orientation(pred)
    loss1 = one_orientation(1.0 - pred)
    return (loss0, loss1)


def pairwise_relation_loss(pred, target, energy, occ):
    occ = occ.clamp(0.0, 1.0)
    energy_masked = energy.clamp_min(0.0) * occ
    total = None
    denom = None
    scale = pred.shape[-1] / 32  # the offsets are given in voxels of a 32³ grid
    for offset in cfg.PAIRWISE_OFFSETS:
        shifts = tuple(int(round(d * scale)) for d in offset)
        dims = (2, 3, 4)
        pred_shift = torch.roll(pred, shifts=shifts, dims=dims)
        target_shift = torch.roll(target, shifts=shifts, dims=dims)
        occ_shift = torch.roll(occ, shifts=shifts, dims=dims)
        energy_shift = torch.roll(energy_masked, shifts=shifts, dims=dims)
        pair_w = (
            occ
            * occ_shift
            * torch.sqrt(torch.clamp_min(torch.minimum(energy_masked, energy_shift), 0.0) + 1e-12)
        )
        rel_pred = torch.abs(pred - pred_shift)
        rel_true = torch.abs(target - target_shift)
        err = torch.abs(rel_pred - rel_true)
        term = (pair_w * err).flatten(1).sum(dim=1)
        dsum = pair_w.flatten(1).sum(dim=1)
        total = term if total is None else total + term
        denom = dsum if denom is None else denom + dsum
    return (total / denom.clamp_min(1e-08)).mean()


def leading_migration_loss(pred, target, energy, occ):
    occ = occ.clamp(0.0, 1.0)
    w = energy.clamp_min(0.0) * occ
    total = w.flatten(1).sum(dim=1).clamp_min(1e-10)
    e_a_true = (w * target).flatten(1).sum(dim=1)
    e_b_true = total - e_a_true
    a_leads = e_a_true >= e_b_true
    lead_true = torch.where(a_leads, e_a_true, e_b_true)

    def one_orientation(p):
        e_a_pred = (w * p).flatten(1).sum(dim=1)
        e_b_pred = total - e_a_pred
        lead_pred = torch.where(a_leads, e_a_pred, e_b_pred)
        return torch.abs(lead_pred - lead_true) / total

    return (one_orientation(pred), one_orientation(1.0 - pred))


def soft_bce_kl_loss(logits, target, occ):
    occ = occ.clamp(0.0, 1.0)
    target = target.clamp(0.0, 1.0)
    denom = occ.flatten(1).sum(dim=1).clamp_min(1.0)
    t_safe = target.clamp(1e-06, 1.0 - 1e-06)
    entropy = -(t_safe * torch.log(t_safe) + (1.0 - t_safe) * torch.log(1.0 - t_safe))
    entropy = torch.where((target <= 0.0) | (target >= 1.0), torch.zeros_like(entropy), entropy)

    def one_orientation(z, t):
        ce = F.binary_cross_entropy_with_logits(z, t, reduction="none")
        kl = (ce - entropy).clamp_min(0.0)
        return (occ * kl).flatten(1).sum(dim=1) / denom

    return (one_orientation(logits, target), one_orientation(-logits, target))


def resolve_orientation(pair_list, weights, cached, margin):
    total0 = None
    total1 = None
    for (l0, l1), w in zip(pair_list, weights):
        total0 = w * l0 if total0 is None else total0 + w * l0
        total1 = w * l1 if total1 is None else total1 + w * l1
    if cached is None or margin <= 0.0:
        chosen = (total1 < total0).to(torch.long)
    else:
        cached = cached.to(total0.device)
        held = torch.where(cached.bool(), total1, total0)
        alt = torch.where(cached.bool(), total0, total1)
        flip = alt < held - margin
        chosen = torch.where(flip, 1 - cached, cached)
    loss = torch.where(chosen.bool(), total1, total0).mean()
    return (loss, chosen.detach())


def combined_voxel_loss(pred, target, energy, occ, cached_orientation=None, logits=None):
    main_pair = fraction_loss(pred, target, energy, occ)
    balance_pair = energy_balance_loss(pred, target, energy, occ)
    consistency_pair = spatial_consistency_loss(pred, target, energy, occ)
    pair_list = [main_pair, balance_pair, consistency_pair]
    weight_list = [1.0, cfg.ENERGY_BALANCE_WEIGHT, cfg.SPATIAL_CONSISTENCY_WEIGHT]
    if cfg.LEADING_MIGRATION_WEIGHT > 0.0:
        pair_list.append(leading_migration_loss(pred, target, energy, occ))
        weight_list.append(cfg.LEADING_MIGRATION_WEIGHT)
    if logits is not None and cfg.SOFT_BCE_WEIGHT > 0.0:
        pair_list.append(soft_bce_kl_loss(logits, target, occ))
        weight_list.append(cfg.SOFT_BCE_WEIGHT)
    loss, chosen = resolve_orientation(
        pair_list,
        weight_list,
        cached_orientation if cfg.USE_SHARED_ORIENTATION else None,
        cfg.ORIENTATION_MARGIN if cfg.USE_SHARED_ORIENTATION else 0.0,
    )
    loss = loss + cfg.PAIRWISE_RELATION_WEIGHT * pairwise_relation_loss(pred, target, energy, occ)
    return (loss, chosen)


def aux_fraction_loss(aux_pred, target_half, energy_half, occ_half, chosen):
    """The deep-supervision head at half resolution; targets from pool_fraction_targets_half."""
    l0, l1 = fraction_loss(aux_pred, target_half, energy_half, occ_half)
    return torch.where(chosen.bool(), l1, l0).mean()


def fraction_loss(pred, target, energy, occ):
    occ = occ.clamp(0.0, 1.0)
    q_w = qasim_fraction_weight(target, energy, occ)
    q_denom = q_w.flatten(1).sum(dim=1).clamp_min(1e-08)
    e_w = energy.clamp_min(0.0) * occ
    e_denom = e_w.flatten(1).sum(dim=1).clamp_min(1e-08)
    err0 = pred - target
    err1 = 1.0 - pred - target
    abs0 = torch.abs(err0)
    abs1 = torch.abs(err1)
    q_mae0 = (q_w * abs0).flatten(1).sum(dim=1) / q_denom
    q_mae1 = (q_w * abs1).flatten(1).sum(dim=1) / q_denom
    e_mae0 = (e_w * abs0).flatten(1).sum(dim=1) / e_denom
    e_mae1 = (e_w * abs1).flatten(1).sum(dim=1) / e_denom
    v_denom = occ.flatten(1).sum(dim=1).clamp_min(1.0)
    v_mae0 = (occ * abs0).flatten(1).sum(dim=1) / v_denom
    v_mae1 = (occ * abs1).flatten(1).sum(dim=1) / v_denom
    mixed = 4.0 * target * (1.0 - target)
    overlap_w = (1.0 + cfg.OVERLAP_WEIGHT * mixed) * occ
    o_denom = overlap_w.flatten(1).sum(dim=1).clamp_min(1e-08)
    o_mae0 = (overlap_w * abs0).flatten(1).sum(dim=1) / o_denom
    o_mae1 = (overlap_w * abs1).flatten(1).sum(dim=1) / o_denom
    mse0 = (q_w * err0.pow(2)).flatten(1).sum(dim=1) / q_denom
    mse1 = (q_w * err1.pow(2)).flatten(1).sum(dim=1) / q_denom
    hub0 = F.smooth_l1_loss(pred, target, reduction="none", beta=cfg.HUBER_BETA)
    hub1 = F.smooth_l1_loss(1.0 - pred, target, reduction="none", beta=cfg.HUBER_BETA)
    hub0 = (q_w * hub0).flatten(1).sum(dim=1) / q_denom
    hub1 = (q_w * hub1).flatten(1).sum(dim=1) / q_denom
    loss0 = (
        cfg.V_MAE_WEIGHT * v_mae0
        + cfg.Q_MAE_WEIGHT * q_mae0
        + cfg.E_MAE_WEIGHT * e_mae0
        + cfg.O_MAE_WEIGHT * o_mae0
        + cfg.MSE_WEIGHT * mse0
        + cfg.HUBER_WEIGHT * hub0
    )
    loss1 = (
        cfg.V_MAE_WEIGHT * v_mae1
        + cfg.Q_MAE_WEIGHT * q_mae1
        + cfg.E_MAE_WEIGHT * e_mae1
        + cfg.O_MAE_WEIGHT * o_mae1
        + cfg.MSE_WEIGHT * mse1
        + cfg.HUBER_WEIGHT * hub1
    )
    return (loss0, loss1)


def pool_fraction_targets_half(target, energy, occ):
    """A fraction, energy and occupancy on 2x2x2 blocks (the grid at half resolution)."""
    block = 8.0
    occ = occ.clamp(0.0, 1.0)
    energy_masked = energy.clamp_min(0.0) * occ
    e_a = F.avg_pool3d(energy_masked * target, kernel_size=2, stride=2) * block
    e_half = F.avg_pool3d(energy_masked, kernel_size=2, stride=2) * block
    occ_half = F.max_pool3d(occ, kernel_size=2, stride=2)
    target_half = (e_a / e_half.clamp_min(1e-12)).clamp(0.0, 1.0)
    return (target_half, e_half, occ_half)


def choose_event_orientation(pred, target, energy):
    w = energy
    denom = w.sum().clamp_min(1e-08)
    err0 = (w * (pred - target).pow(2)).sum() / denom
    err1 = (w * (1.0 - pred - target).pow(2)).sum() / denom
    swapped = bool((err1 < err0).item())
    best = 1.0 - pred if swapped else pred
    return (best, swapped)

