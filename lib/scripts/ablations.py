"""The ablations behind the architecture choices; results go to vizualizations/ablations.

python ablations.py energy_calo_context          energy_absolute with the calorimetric context
python ablations.py segmentation_offsets_trans   segmentation_trans with the sub-voxel offsets
python ablations.py segmentation_no_hit_encoder  segmentation_absolute without the hit encoder
python ablations.py energy_no_hit_encoder        energy_absolute without the hit encoder
python ablations.py segmentation_narrow          segmentation_absolute with narrower 24/48/96 channels

Compare with the metrics of the default models in vizualizations/summary.json.
"""

import argparse
import copy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from lib import registry, runner  # noqa: E402
from lib.models import energy, segmentation  # noqa: E402

NO_HIT_SLOTS = {"absolute": 0, "trans": 0, "local": 0}
ABLATIONS = {
    "energy_calo_context": (
        "energy_absolute",
        {"energy": {"MODEL_CFG": dict(copy.deepcopy(energy.config.MODEL_CFG), calo_context=True)}},
    ),
    "segmentation_no_hit_encoder": (
        "segmentation_absolute",
        {"segmentation": {"HIT_SLOTS_BY_SYSTEM": NO_HIT_SLOTS}},
    ),
    "segmentation_narrow": (
        "segmentation_absolute",
        {"segmentation": {"BASE_CH": 24, "MID_CH": 48, "BOT_CH": 96}},
    ),
    "energy_no_hit_encoder": ("energy_absolute", {"energy": {"HIT_SLOTS_BY_SYSTEM": NO_HIT_SLOTS}}),
    "segmentation_offsets_trans": (
        "segmentation_trans",
        {
            "segmentation": {
                "SUBVOXEL_OFFSETS_BY_SYSTEM": dict(
                    segmentation.config.SUBVOXEL_OFFSETS_BY_SYSTEM, trans=True
                )
            }
        },
    ),
}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("names", nargs="+", choices=list(ABLATIONS))
    args = parser.parse_args()
    dataset, df = runner.load_dataset()
    root = Path(registry.OUTPUT_DIR) / "ablations"
    for name in args.names:
        key, config = ABLATIONS[name]
        runner.run(
            [key],
            df,
            dataset,
            train=True,
            config=config,
            checkpoint_dir=str(root / name / "checkpoints"),
            output_dir=str(root / name),
        )


if __name__ == "__main__":
    main()
