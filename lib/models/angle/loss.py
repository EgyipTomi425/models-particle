"""Training loss."""

import torch.nn.functional as F

from . import config as cfg


def angle_loss(out, y):
    u = cfg.ANGLE_LOSS_UNIT
    main = F.smooth_l1_loss(out["theta"] / u, y / u, beta=cfg.HUBER_BETA)
    geo = F.smooth_l1_loss(out["theta_geo"] / u, y / u, beta=cfg.HUBER_BETA)
    return main + cfg.GEO_AUX_WEIGHT * geo

