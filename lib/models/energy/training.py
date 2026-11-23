"""Training loop, optimizer and checkpoint helpers."""

import time

import numpy as np
import torch
import torch.nn as nn

from ...common.coords import D4
from . import config as cfg
from .data import apply_xy_lattice_augmentation
from .loss import energy_loss
from .metrics import evaluate


def build_optimizer(
    model: nn.Module, lr: float = 0.0003, weight_decay: float = 0.0001
) -> torch.optim.AdamW:
    decay, no_decay = ([], [])
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or "bias" in name or "ls1" in name or ("ls2" in name):
            no_decay.append(p)
        else:
            decay.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
    )


def build_optimizer_and_scheduler(model, steps_per_epoch):
    optimizer = build_optimizer(model, lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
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


def clone_state(state):
    return {
        k: v.detach().clone().float() if v.is_floating_point() else v.detach().clone()
        for k, v in state.items()
    }


def ema_update(ema_state, model_state, decay):
    with torch.no_grad():
        for k, v in ema_state.items():
            src = model_state[k].detach()
            if v.is_floating_point():
                v.mul_(decay).add_(src.float(), alpha=1.0 - decay)
            else:
                v.copy_(src)


@torch.no_grad()
def recalibrate_batchnorm(model, batches, device, amp, amp_dtype):
    """Population statistics of every BatchNorm layer for the current weights (SWA's
    update_bn, PreciseBN): averaged (EMA) weights never ran in training, so the averaged
    running statistics do not belong to them."""
    norms = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    momenta = [m.momentum for m in norms]
    for m in norms:
        m.reset_running_stats()
        m.momentum = None  # cumulative average over the batches below
    model.train()
    for batch in batches:
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp):
            model(batch["x"])
    for m, momentum in zip(norms, momenta):
        m.momentum = momentum
    model.eval()


def fit(model, train_batches, val_batches, table, device, amp, amp_dtype, symmetry=D4):
    optimizer, scheduler = build_optimizer_and_scheduler(model, len(train_batches))
    scaler = torch.amp.GradScaler("cuda", enabled=bool(amp and amp_dtype is torch.float16))
    ema_state = clone_state(model.state_dict())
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
                x = apply_xy_lattice_augmentation(x, aug_rng, symmetry)
            y = batch["y"]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp):
                out = model(x)
            loss = energy_loss(out.float(), y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ema_update(ema_state, model.state_dict(), cfg.EMA_DECAY)
            running += loss.detach()
        train_loss = float(running) / max(len(train_batches), 1)
        metrics, _, _ = evaluate(model, val_batches, device, amp, table)
        raw_backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict({k: v.clone() for k, v in ema_state.items()})
        recalibrate_batchnorm(
            model, train_batches[: cfg.BN_RECALIBRATION_BATCHES], device, amp, amp_dtype
        )
        ema_eval_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        ema_metrics, _, _ = evaluate(model, val_batches, device, amp, table)
        model.load_state_dict(raw_backup)
        del raw_backup
        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"E{epoch + 1}/{cfg.NUM_EPOCHS} | tr={train_loss:.4f} va={metrics['val_loss']:.4f} | MAE={metrics['mae_gev']:.4f} GeV RMSE={metrics['rmse_gev']:.4f} bias={metrics['bias_gev']:+.4f} R²={metrics['r2']:.4f} | EMA MAE={ema_metrics['mae_gev']:.4f} | lr={lr_now:.2e} | {time.time() - t_ep:.1f}s"
        )
        history.append(
            dict(
                epoch=epoch + 1,
                train_loss=float(train_loss),
                lr=float(lr_now),
                **{k: float(v) for k, v in metrics.items()},
                ema_mae_gev=float(ema_metrics["mae_gev"]),
                ema_rmse_gev=float(ema_metrics["rmse_gev"]),
            )
        )
        for source, cand, state in (
            ("raw", metrics, model.state_dict()),
            ("ema", ema_metrics, ema_eval_state),
        ):
            if np.isfinite(cand["mae_gev"]) and cand["mae_gev"] < best["score"]:
                best.update(
                    score=float(cand["mae_gev"]),
                    source=source,
                    epoch=epoch + 1,
                    state={k: v.detach().cpu().clone() for k, v in state.items()},
                )
    if best["state"] is None:
        raise RuntimeError("No finite best checkpoint.")
    return (best, history)
