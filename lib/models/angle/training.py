"""Training loop, optimizer and checkpoint helpers."""

import time

import numpy as np
import torch

from ...common.coords import D4
from . import config as cfg
from .data import apply_xy_lattice_augmentation
from .loss import angle_loss
from .metrics import evaluate


def build_optimizer(model, steps_per_epoch):
    decay, no_decay = ([], [])
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 else decay).append(p)
    optimizer = torch.optim.AdamW(
        [
            dict(params=decay, weight_decay=cfg.WEIGHT_DECAY),
            dict(params=no_decay, weight_decay=0.0),
        ],
        lr=cfg.LR,
    )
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


def fit(model, train_batches, val_batches, table, coord_grids, device, amp, symmetry=D4):
    optimizer, scheduler = build_optimizer(model, len(train_batches))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ema_state = {k: v.detach().clone().float() for k, v in model.state_dict().items()}
    best = dict(score=float("inf"), state=None, source=None, epoch=None)
    order_rng = np.random.default_rng(cfg.SEED + 7)
    history = []
    for epoch in range(cfg.NUM_EPOCHS):
        model.train()
        running = torch.zeros((), device=device)
        t_ep = time.time()
        aug_rng = np.random.default_rng(cfg.SEED + 1000 * (epoch + 1))
        for bi in order_rng.permutation(len(train_batches)):
            batch = train_batches[bi]
            x = batch["x"]
            if cfg.USE_XY_LATTICE_AUGMENTATION:
                x = apply_xy_lattice_augmentation(x, aug_rng, coord_grids, symmetry)
            y = batch["y"]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                out = model(x)
            loss = angle_loss(out, y)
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
        metrics, _, _ = evaluate(model, val_batches, device, amp, table)
        raw_backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict({k: v.clone() for k, v in ema_state.items()})
        ema_metrics, _, _ = evaluate(model, val_batches, device, amp, table)
        model.load_state_dict(raw_backup)
        del raw_backup
        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"E{epoch + 1}/{cfg.NUM_EPOCHS} | tr={train_loss:.4f} va={metrics['val_loss']:.4f} | MAE={metrics['mae_mrad']:.3f} mrad RMSE={metrics['rmse_mrad']:.3f} bias={metrics['bias_mrad']:+.3f} | EMA MAE={ema_metrics['mae_mrad']:.3f} | lr={lr_now:.2e} | {time.time() - t_ep:.1f}s"
        )
        history.append(
            dict(
                epoch=epoch + 1,
                train_loss=float(train_loss),
                lr=float(lr_now),
                **{k: float(v) for k, v in metrics.items()},
                ema_mae_mrad=float(ema_metrics["mae_mrad"]),
                ema_rmse_mrad=float(ema_metrics["rmse_mrad"]),
            )
        )
        for source, cand, state in (
            ("raw", metrics, model.state_dict()),
            ("ema", ema_metrics, ema_state),
        ):
            if np.isfinite(cand["mae_mrad"]) and cand["mae_mrad"] < best["score"]:
                best.update(
                    score=float(cand["mae_mrad"]),
                    source=source,
                    epoch=epoch + 1,
                    state={k: v.detach().cpu().clone() for k, v in state.items()},
                )
    if best["state"] is None:
        raise RuntimeError("No finite best checkpoint.")
    return (best, history)
