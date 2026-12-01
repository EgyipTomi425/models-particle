"""Settings. Read as cfg.NAME at call time, so run-time overrides take effect."""

GRID_SIZE = 32
LIMIT = 3.0
TARGET_COLUMN_PREFIX = "incoming_theta_"
USE_XY_LATTICE_AUGMENTATION = True
USE_SUBVOXEL_CHANNELS = True
N_EXTRA_CHANNELS = 6
NHIT_SCALE = 10.0
EXTRA_DX_INDEX = 3
EXTRA_DY_INDEX = 4
USE_GEOMETRIC_ANGLE_CHANNELS = True
N_GEO_CHANNELS = 2
THETA_SPREAD_SCALE = 0.05
# time since the particle's first voxel: a shower develops along its direction at ~c, so the
# time gradient points along the incident direction, which the translated frame otherwise
# only shows through the shower shape
# Off by default: the contribution time must never be a model input (team rule of 2026-12-01; research
# only). Set True only to reload a checkpoint trained with it.
USE_TIME_CHANNEL = False
TIME_CLIP_NS = 50.0
TIME_SCALE_NS = 10.0
GRADCAM_MODE = "abs_grad_act"
GRADCAM_ENERGY_WEIGHT_MODE = "linear"
SHAPCAM_N_PERMUTATIONS = 2048
# permutation orders x (mean occupied voxels + 1) per event; caps the orders in the
# translated/local frames, where a shower covers ~6x more voxels (common/shapcam.py)
SHAPCAM_EVAL_BUDGET = 2048 * 16
# coalitions per call: each holds the event's players x channels (32³: up to ~1300 x 40)
SHAPCAM_EVAL_CHUNK = 8192
USE_TTA_FINAL_EVAL = True
TRAIN_BATCH_SIZE = 64
VAL_BATCH_SIZE = 128
# Grad-CAM keeps the whole 32³ forward for the backward pass: explain in smaller batches
EXPLAIN_BATCH_SIZE = 32
VAL_FRACTION = 0.2
NUM_EPOCHS = 8
SEED = 42
EMA_DECAY = 0.999
BASE_CH = 40
MID_CH = 80
BOT_CH = 160
CONTEXT_DIM = 256
# a higher peak (1e-3) is unstable at 32³
LR = 0.0007
WEIGHT_DECAY = 0.0001
ONECYCLE_PCT_START = 0.15
GRAD_CLIP = 1.0
USE_AMP = True
ANGLE_LOSS_UNIT = 0.01
HUBER_BETA = 0.2
GEO_AUX_WEIGHT = 0.3
RESIDUAL_SCALE = 0.02
MRAD = 1000.0
REQUIRED_COLUMNS = [
    "event_number",
    "energy",
    "particle_origin",
    TARGET_COLUMN_PREFIX + "A",
    TARGET_COLUMN_PREFIX + "B",
    "incoming_phi_A",
    "incoming_phi_B",
    "incoming_momentum_A",
    "incoming_momentum_B",
]
TIME_COLUMNS = ["earliest_contribution_time_A", "earliest_contribution_time_B"]
SPLIT_COLUMNS = ["cellID"]
SEPARATE_SHARED_HITS = True
# Where the network's theta estimate starts from before the learned residual:
# "geometric"  softmax-weighted polar angle of the voxels as seen from the interaction
#              point: the impact position alone gives theta to ~6 mrad in absolute coordinates
# "mean"       the training mean of theta. Translating removes the impact position (the
#              voxel polar angles seen from the shower start scatter by ~200 mrad, the
#              first layer sits at 90 degrees) and in the local frame z' already is the
#              incident direction, so there theta has to come from the shower shape.
PRIOR_BY_SYSTEM = {"absolute": "geometric", "trans": "mean", "local": "mean"}
RESIDUAL_SCALE_BY_PRIOR = {"geometric": RESIDUAL_SCALE, "mean": 0.15}
