"""Training loss."""

import torch.nn.functional as F

from . import config as cfg


def energy_loss(pred, y):
    return F.smooth_l1_loss(pred.view(-1), y.view(-1), beta=cfg.HUBER_BETA)

