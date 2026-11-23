"""Voxel-level physics features and network outputs for the surrogate of the segmentation model."""

import numpy as np
import torch
import torch.nn.functional as F

from ...distill.surrogate import SurrogateData
from . import config as cfg

VOXEL_FEATURES = [
    "E_voxel",
    "E_voxel_frac",
    "n_hits",
    "spread",
    "max_hit_frac",
    "dist_to_centroid",
    "r_to_centroid",
    "depth_from_first",
    "z",
    "neighbour_E_frac",
    "n_neighbours",
    "event_n_voxels",
]


@torch.no_grad()
def voxel_rows(model, batches, device, coord_grids, energy_mean, energy_std, amp, max_events):
    """Features, network decisiveness |2p - 1| and true decisiveness |2f - 1| per voxel."""
    model.eval()
    feats, pred, truth = [], [], []
    n_events = 0
    kernel = torch.ones((1, 1, 3, 3, 3))
    for batch in batches:
        x, target, energy, occ, meta = batch.dense(coord_grids, energy_mean, energy_std, meta=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits, _ = model(x)
        p = torch.sigmoid(logits.float()).cpu()
        target, energy, occ = target.cpu(), energy.cpu(), occ.cpu()
        dense_extra = meta["dense_extra"].cpu()
        neighbour_e = F.conv3d(energy, kernel, padding=1) - energy
        neighbour_n = F.conv3d(occ, kernel, padding=1) - occ
        for b in range(energy.shape[0]):
            valid = meta["mask"][b]
            if not np.any(valid):
                continue
            ijk = meta["ijk"][b][valid]
            i, j, k = ijk[:, 0], ijk[:, 1], ijk[:, 2]
            e = meta["energy"][b][valid].astype(np.float64)
            xyz = meta["coords"][b][valid].astype(np.float64)
            extra = dense_extra[b][:, i, j, k].numpy().T
            e_tot = max(e.sum(), 1e-30)
            centroid = (xyz * e[:, None]).sum(axis=0) / e_tot
            d = xyz - centroid
            feats.append(
                np.stack(
                    [
                        e,
                        e / e_tot,
                        extra[:, 0],
                        extra[:, 1],
                        extra[:, 2],
                        np.sqrt((d**2).sum(axis=1)),
                        np.hypot(d[:, 0], d[:, 1]),
                        xyz[:, 2] - xyz[:, 2].min(),
                        xyz[:, 2],
                        neighbour_e[b, 0, i, j, k].numpy() / e_tot,
                        neighbour_n[b, 0, i, j, k].numpy(),
                        np.full(len(e), float(len(e))),
                    ],
                    axis=1,
                )
            )
            pred.append(np.abs(2.0 * p[b, 0, i, j, k].numpy() - 1.0))
            truth.append(np.abs(2.0 * target[b, 0, i, j, k].numpy() - 1.0))
            n_events += 1
        if n_events >= max_events:
            break
    return np.concatenate(feats), np.concatenate(pred), np.concatenate(truth)


def surrogate_data(pipeline, max_train_events=4000):
    args = (
        pipeline.device,
        pipeline.coord_grids,
        pipeline.energy_mean,
        pipeline.energy_std,
        pipeline.amp,
    )
    train_ids = pipeline.train_ids[:max_train_events]
    train_batches = pipeline.voxels.batches(train_ids, cfg.VAL_BATCH_SIZE, False, cfg.SEED)
    x_tr, p_tr, t_tr = voxel_rows(pipeline.model, train_batches, *args, len(train_ids))
    x_va, p_va, t_va = voxel_rows(
        pipeline.model, pipeline.val_batches, *args, len(pipeline.val_ids)
    )
    return SurrogateData(
        feature_names=list(VOXEL_FEATURES),
        x_train=x_tr,
        network_train=p_tr,
        x_val=x_va,
        network_val=p_va,
        truth_train=t_tr,
        truth_val=t_va,
        target_label="döntöttség |2·f_A − 1| voxelenként",
        unit="",
        description=(
            "Voxelenkénti szurrogát: mennyire határozottan sorolja a háló a voxelt az egyik "
            "részecskéhez (0 = 50/50, 1 = tiszta). A koordináta-jellemzők a modell saját, "
            "standardizált keretében értendők."
        ),
    )
