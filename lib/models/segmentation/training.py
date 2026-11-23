"""Training loop, optimizer and checkpoint helpers."""

import time

import numpy as np
import torch

from ...common.coords import D4
from . import config as cfg
from .data import apply_xy_lattice_augmentation
from .loss import aux_fraction_loss, combined_voxel_loss, pool_fraction_targets_half
from .metrics import evaluate, selection_score


def build_optimizer(model, steps_per_epoch):
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=cfg.LR,
        steps_per_epoch=max(1, steps_per_epoch),
        epochs=cfg.NUM_EPOCHS,
        pct_start=cfg.ONECYCLE_PCT_START,
        div_factor=10.0,
        final_div_factor=100.0,
    )
    return (optimizer, scheduler)


def fit(
    model,
    train_batches,
    val_batches,
    coord_grids,
    energy_mean,
    energy_std,
    device,
    amp,
    symmetry=D4,
):
    """train_batches / val_batches: data.VoxelBatch lists; everything stays on the device.

    Returns (best state by selection score, lowest overlap_core_mae seen, history)."""

    def validation_metrics():
        return evaluate(model, val_batches, device, coord_grids, energy_mean, energy_std, amp)

    optimizer, scheduler = build_optimizer(model, len(train_batches))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ema_state = {k: v.detach().clone().float() for k, v in model.state_dict().items()}
    best = dict(score=float("inf"), state=None, source=None)
    best_overlap = dict(overlap_core_mae=float("inf"), epoch=None, source=None)
    orientation_cache = {}
    history = []
    for epoch in range(cfg.NUM_EPOCHS):
        model.train()
        running = torch.zeros((), device=device)
        t_ep = time.time()
        aug_rng = np.random.default_rng(cfg.SEED + 1000 * (epoch + 1))
        for batch_index, batch in enumerate(train_batches):
            x, target, energy, occ, meta = batch.dense(coord_grids, energy_mean, energy_std)
            if cfg.USE_XY_LATTICE_AUGMENTATION:
                x, target, energy, occ, _, _ = apply_xy_lattice_augmentation(
                    target,
                    energy,
                    occ,
                    coord_grids,
                    energy_mean,
                    energy_std,
                    aug_rng,
                    meta["dense_extra"] if cfg.USE_SUBVOXEL_CHANNELS else None,
                    symmetry,
                    meta["dense_slots"],
                )
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits, aux_logits = model(x)
                pred = torch.sigmoid(logits)
                aux_pred = torch.sigmoid(aux_logits)
                voxel_loss, chosen = combined_voxel_loss(
                    pred, target, energy, occ, orientation_cache.get(batch_index), logits
                )
                target_half, energy_half, occ_half = pool_fraction_targets_half(target, energy, occ)
                aux_loss = aux_fraction_loss(aux_pred, target_half, energy_half, occ_half, chosen)
                loss = voxel_loss + cfg.AUX_LOSS_WEIGHT * aux_loss
            orientation_cache[batch_index] = chosen
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            with torch.no_grad():
                msd = model.state_dict()
                for k, v in ema_state.items():
                    v.mul_(cfg.EMA_DECAY).add_(msd[k].detach().float(), alpha=1.0 - cfg.EMA_DECAY)
            running += loss.detach()
        train_loss = float(running) / max(len(train_batches), 1)
        metrics = validation_metrics()
        raw_backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict({k: v.clone() for k, v in ema_state.items()})
        ema_metrics = validation_metrics()
        model.load_state_dict(raw_backup)
        del raw_backup
        score, ema_score = (selection_score(metrics), selection_score(ema_metrics))
        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"E{epoch + 1}/{cfg.NUM_EPOCHS} | tr={train_loss:.5f} va={metrics['val_loss']:.5f} | MAE={metrics['voxel_mae']:.4f} E-MAE={metrics['energy_weighted_mae']:.4f} coreMAE={metrics['overlap_core_mae']:.4f} | score={score:.4f} emaScore={ema_score:.4f} | lr={lr_now:.2e} | {time.time() - t_ep:.1f}s"
        )
        history.append(
            dict(
                epoch=epoch + 1,
                train_loss=float(train_loss),
                lr=float(lr_now),
                score=float(score),
                ema_score=float(ema_score),
                **{k: float(v) for k, v in metrics.items() if np.isscalar(v)},
            )
        )
        for source, cand_score, cand, state in (
            ("raw", score, metrics, model.state_dict()),
            ("ema", ema_score, ema_metrics, ema_state),
        ):
            if np.isfinite(cand_score) and cand_score < best["score"]:
                best.update(
                    score=float(cand_score),
                    source=source,
                    state={k: v.detach().cpu().clone() for k, v in state.items()},
                )
            core = cand["overlap_core_mae"]
            if np.isfinite(core) and core < best_overlap["overlap_core_mae"]:
                best_overlap.update(epoch=epoch + 1, source=source, overlap_core_mae=float(core))
    if best["state"] is None:
        raise RuntimeError("No finite best checkpoint.")
    return (best, best_overlap, history)
