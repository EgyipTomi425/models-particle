"""Settings. Read as cfg.NAME at call time, so run-time overrides take effect."""

GRID_SIZE = 32
LIMIT = 3.0
USE_XY_LATTICE_AUGMENTATION = True
USE_SUBVOXEL_CHANNELS = True
N_EXTRA_CHANNELS = 6
NHIT_SCALE = 10.0
EXTRA_DX_INDEX = 3
EXTRA_DY_INDEX = 4
GRADCAM_MODE = "abs_grad_act"
GRADCAM_ENERGY_WEIGHT_MODE = "linear"
GRADCAM_TARGET = "split_decisiveness"
USE_TTA_FINAL_EVAL = True
TRAIN_BATCH_SIZE = 16
VAL_BATCH_SIZE = 64
VAL_FRACTION = 0.2
NUM_EPOCHS = 8
SEED = 42
EMA_DECAY = 0.995
BASE_CH = 32
MID_CH = 80
BOT_CH = 160
LR = 0.0005
WEIGHT_DECAY = 0.0001
ONECYCLE_PCT_START = 0.3
GRAD_CLIP = 1.0
USE_AMP = True
HUBER_WEIGHT = 0.05
HUBER_BETA = 0.05
OVERLAP_WEIGHT = 0.35
OVERLAP_LO = 0.2
OVERLAP_HI = 0.8
AUX_LOSS_WEIGHT = 0.12
ENERGY_BALANCE_WEIGHT = 0.12
SPATIAL_CONSISTENCY_WEIGHT = 0.08
PAIRWISE_RELATION_WEIGHT = 0.1
ORIENTATION_MARGIN = 0.02
USE_SHARED_ORIENTATION = True
SOFT_BCE_WEIGHT = 0.25
LEADING_MIGRATION_WEIGHT = 0.06
# in voxels of a 32³ grid; loss.py rescales them for other grid sizes
PAIRWISE_OFFSETS = (
    (4, 0, 0),
    (0, 4, 0),
    (8, 0, 0),
    (0, 8, 0),
    (6, 6, 0),
    (12, 0, 0),
    (0, 12, 0),
    (0, 0, 6),
)
V_MAE_WEIGHT = 0.4
Q_MAE_WEIGHT = 0.27
E_MAE_WEIGHT = 0.1
O_MAE_WEIGHT = 0.18
MSE_WEIGHT = 0.04
REQUIRED_COLUMNS = ["event_number", "energy", "particle_origin"]
# the A+B rows are split into their A and B parts with the source file (common/shared_hits.py)
SPLIT_COLUMNS = [
    "cellID",
    "incoming_momentum_A",
    "incoming_theta_A",
    "incoming_momentum_B",
    "incoming_theta_B",
]
SEPARATE_SHARED_HITS = True
# Sub-voxel offset channels (dx, dy, dz) per coordinate system. In trans/local every hit
# sits in its own particle's frame, so the offsets of A and B hits follow two different
# cell lattices: a shortcut to the answer that does not exist in real data.
SUBVOXEL_OFFSETS_BY_SYSTEM = {"absolute": True, "trans": False, "local": False}

# Hit encoder (PVCNN-style point branch, common/layers.py VoxelHitEncoder): the most
# energetic hits of every voxel, 3 features each, pooled into HIT_CHANNELS channels. At 32³
# a voxel holds 5 hits on average in the detector frame (99 %: 31) and 1.4 in the
# translated/local frames (99 %: 3). 0 switches it off.
HIT_SLOTS_BY_SYSTEM = {"absolute": 16, "trans": 4, "local": 4}
HIT_CHANNELS = 16
HIT_HIDDEN = 32
# two exchangeable particle queries on top of the U-Net (model.ParticleQueryHead). They give
# the voxels a global picture of both showers, which the translated/local frames need (the
# showers lie on top of each other there); in the detector frame the local U-Net already
# separates the showers and the queries only add noise on non-overlapping events
PARTICLE_QUERIES_BY_SYSTEM = {"absolute": False, "trans": True, "local": True}
