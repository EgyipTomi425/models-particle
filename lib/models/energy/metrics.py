"""Validation metrics, analytic baselines and prediction."""

import numpy as np
import torch

from ...common.coords import D4
from . import config as cfg
from .data import d4_forward_features
from .loss import energy_loss


def compute_energy_metrics(pred, true):
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    ok = np.isfinite(pred) & np.isfinite(true)
    pred = pred[ok]
    true = true[ok]
    if pred.size == 0:
        return dict(n=0)
    r = pred - true
    a = np.abs(r)
    ss_res = float((r**2).sum())
    ss_tot = float(((true - true.mean()) ** 2).sum())
    nonzero = true > 1e-06
    out = dict(
        n=int(pred.size),
        mae_gev=float(a.mean()),
        rmse_gev=float(np.sqrt((r**2).mean())),
        bias_gev=float(r.mean()),
        median_abs_gev=float(np.median(a)),
        q68_abs_gev=float(np.quantile(a, 0.68)),
        q95_abs_gev=float(np.quantile(a, 0.95)),
        r2=float(1.0 - ss_res / max(ss_tot, 1e-30)),
        mape_pct=(
            float((a[nonzero] / true[nonzero]).mean() * 100.0) if np.any(nonzero) else float("nan")
        ),
        within_0p5gev=float((a < 0.5).mean()),
        within_1gev=float((a < 1.0).mean()),
    )
    for base in cfg.ACCURACY_BASES:
        out[f"bin_acc_{base}gev"] = float((np.round(pred / base) == np.round(true / base)).mean())
        out[f"round_acc_{base}gev"] = float(
            np.isclose(
                np.round(pred / base) * base, np.round(true / base) * base, atol=1e-06
            ).mean()
        )
    return out


def calorimetric_baselines(table, train_ids):
    e = table.energy_sum.astype(np.float64)
    nh = table.n_hits_per_event.astype(np.float64)
    y = table.momentum.astype(np.float64)
    ones = np.ones_like(e)
    designs = dict(
        linear_Etot=np.stack([e, ones], axis=1),
        quadratic_Etot=np.stack([e, e * e, ones], axis=1),
        linear_Etot_nhits=np.stack([e, nh, ones], axis=1),
    )
    out = {}
    coefficients = {}
    for name, design in designs.items():
        coef, *_ = np.linalg.lstsq(design[train_ids], y[train_ids], rcond=None)
        out[name] = design @ coef
        coefficients[name] = [float(c) for c in coef]
    return (out, coefficients)


@torch.no_grad()
def predict_batches(model, batches, device, amp_enabled, tta=False, symmetry=D4):
    model.eval()
    all_ids = []
    all_pred = []
    losses = []
    elements = list(symmetry) if tta else [(0, False)]
    for batch in batches:
        x = batch["x"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        preds = []
        for k, f in elements:
            xv = d4_forward_features(x, k, f) if tta else x
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16 if cfg.AMP_DTYPE == "bfloat16" else torch.float16,
                enabled=amp_enabled,
            ):
                out = model(xv)
            preds.append(out.float())
        pred = torch.stack(preds).mean(dim=0)
        losses.append(float(energy_loss(pred, y)))
        all_ids.append(batch["ids"])
        all_pred.append(pred.view(-1).cpu().numpy())
    return (
        np.concatenate(all_ids),
        np.concatenate(all_pred).astype(np.float64),
        float(np.mean(losses)) if losses else float("nan"),
    )


def evaluate(model, batches, device, amp_enabled, table, tta=False, symmetry=D4):
    ids, pred, loss = predict_batches(model, batches, device, amp_enabled, tta, symmetry)
    metrics = compute_energy_metrics(pred, table.momentum[ids])
    metrics["val_loss"] = loss
    return (metrics, ids, pred)


def print_rounded_accuracy(y_true, y_pred):
    print("\nKerekített pontosság (bin-egyezés):")
    for base in cfg.ACCURACY_BASES:
        acc = np.mean(np.round(y_pred / base) == np.round(y_true / base))
        print(f"  {base} GeV: {acc * 100:.2f}%")
    print("\nKerekített értékek egyezése:")
    for base in cfg.ACCURACY_BASES:
        true_q = np.round(y_true / base) * base
        pred_q = np.round(y_pred / base) * base
        acc = np.mean(np.isclose(pred_q, true_q, atol=1e-06))
        print(f"  {base} GeV: {acc * 100:.2f}%")
