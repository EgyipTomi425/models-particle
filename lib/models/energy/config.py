"""Settings. Read as cfg.NAME at call time, so run-time overrides take effect."""

SEPARATE_SHARED_HITS = True
GRID_SIZE = 32
LIMIT = 3.0
TARGET_COLUMN_PREFIX = "incoming_momentum_"
ENERGY_INPUT_SCALE = 1.0
USE_XY_LATTICE_AUGMENTATION = True
GRADCAM_MODE = "abs_grad_act"
GRADCAM_ENERGY_WEIGHT_MODE = "linear"
GRADCAM_LAYER = "cnn.l0"
SHAPCAM_N_PERMUTATIONS = 16
# permutation orders x (mean players + 1) per event; caps the orders in the translated/local
# frames, where a shower covers ~6x more voxels (common/shapcam.py)
SHAPCAM_EVAL_BUDGET = 16 * 40
# players are SHAPCAM_BLOCK³ voxel blocks: every coalition reruns the network behind the
# first block (~70 µs on the H200), so the block size bounds the cost
SHAPCAM_BLOCK = 4
SHAPCAM_EVAL_CHUNK = 512
USE_TTA_FINAL_EVAL = True
TRAIN_BATCH_SIZE = 64
VAL_BATCH_SIZE = 128
# Grad-CAM keeps the whole 32³ forward for the backward pass: explain in smaller batches
EXPLAIN_BATCH_SIZE = 32
VAL_FRACTION = 0.2
NUM_EPOCHS = 8
SEED = 42
EMA_DECAY = 0.995
# training batches that re-estimate the BatchNorm statistics of the EMA weights each epoch
BN_RECALIBRATION_BATCHES = 32
MIN_GRID = 4
N_SCALES = 4
MODEL_CFG = dict(
    base_ch=56,
    d_model=288,
    nhead=8,
    intra_layers=1,
    cross_layers=1,
    inter_layers=2,
    drop_path=0.1,
    block_grid=2,
    n_scales=N_SCALES,
    min_feature_size=MIN_GRID,
    # the total-energy context (model.py) would bypass the layer Shap-CAM explains
    # (scripts/ablations.py energy_calo_context switches it on)
    calo_context=False,
    # software compensation: the most energetic hits of every voxel (energy, in-voxel
    # position; the time since the shower's first hit only with USE_TIME_FEATURE) pooled into 8
    # input channels; the pipeline sets hit_features from USE_TIME_FEATURE
    hit_features=3,
    hit_channels=8,
    hit_hidden=32,
)
# hit slots per voxel: at 32³ a voxel holds 5 hits on average in the detector frame (99 %:
# 31) and 1.4 in the translated/local frames (99 %: 3)
HIT_SLOTS_BY_SYSTEM = {"absolute": 16, "trans": 4, "local": 4}
# Off by default: the contribution time must never be a model input (team rule of 2026-12-01; research
# only). With it off the hit slots carry 3 features. Set True only to reload a checkpoint trained with it.
USE_TIME_FEATURE = False
TIME_CLIP_NS = 50.0
TIME_SCALE_NS = 10.0
LR = 0.0003
WEIGHT_DECAY = 1e-06
ONECYCLE_PCT_START = 0.15
GRAD_CLIP = 1.0
USE_AMP = True
AMP_DTYPE = "bfloat16"
HUBER_BETA = 1.0
ACCURACY_BASES = (1, 2, 5, 10, 20)
REQUIRED_COLUMNS = [
    "event_number",
    "energy",
    "particle_origin",
    TARGET_COLUMN_PREFIX + "A",
    TARGET_COLUMN_PREFIX + "B",
    "incoming_theta_A",
    "incoming_theta_B",
]
TIME_COLUMNS = ["earliest_contribution_time_A", "earliest_contribution_time_B"]
OPTIONAL_COLUMNS = ["cellID", "overlap"]
