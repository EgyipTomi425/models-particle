"""Admin-editable defaults of the visualization UI (lib/ui/defaults.json).

The UI reads the defaults from the manifest (or this file) and an admin page writes them
through set_default(), which validates every value against the model catalogue.

python -m lib.ui.settings show
python -m lib.ui.settings set default_model segmentation_trans --user tamas
python -m lib.ui.settings reset
"""

import argparse
import datetime
import json
import os

from .. import registry
from ..common import coords, datasets

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "defaults.json")
EXPLANATIONS = {
    "gradcam": "Grad-CAM (|gradiens × aktiváció|, nem előjeles)",
    "gradcam_energy": "Grad-CAM, energiával súlyozva",
    "shapcam": "Shap-CAM (előjeles Shapley-hozzájárulás)",
    "shapcam_energy": "Shap-CAM, energiával súlyozva",
}

# Segmentation on absolute coordinates: the translated frame may not exist for real data,
# the local one certainly not (it needs the true incident angle). The view defaults to the
# translated frame, the one that matters for adding showers up.
FACTORY_DEFAULTS = {
    "default_dataset": "combined_20k_v3_coords",
    "default_model": "segmentation_absolute",
    "default_coordinate_system": "trans",
    "default_explanation": "gradcam",
}


def _choices(key):
    if key == "default_dataset":
        return list(datasets.DATASETS)
    if key == "default_model":
        return [s.key for s in registry.all_specs()]
    if key == "default_coordinate_system":
        return list(coords.SYSTEMS)
    if key == "default_explanation":
        return list(EXPLANATIONS)
    raise KeyError(f"Unknown setting {key!r}; settings: {list(FACTORY_DEFAULTS)}")


def validate(settings):
    for key in FACTORY_DEFAULTS:
        if settings.get(key) not in _choices(key):
            raise ValueError(f"{key}={settings.get(key)!r} is not one of {_choices(key)}")
    dataset = datasets.get(settings["default_dataset"])
    model = registry.parse(settings["default_model"])
    for system in (model.coord_system, settings["default_coordinate_system"]):
        if system not in dataset.coordinate_systems:
            raise ValueError(f"{dataset.name} has no {system} coordinates")
    return settings


def load():
    settings = dict(FACTORY_DEFAULTS)
    if os.path.isfile(PATH):
        with open(PATH, encoding="utf-8") as f:
            settings.update(json.load(f))
    return settings


def _write(settings):
    tmp = PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(settings, f, ensure_ascii=False, indent=2)
    os.replace(tmp, PATH)


def set_default(key, value, user=None):
    settings = load()
    _choices(key)
    settings[key] = value
    validate(settings)
    settings["updated_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    settings["updated_by"] = user or os.environ.get("USER", "unknown")
    _write(settings)
    return settings


def reset(user=None):
    settings = dict(FACTORY_DEFAULTS)
    settings["updated_at"] = datetime.datetime.now().isoformat(timespec="seconds")
    settings["updated_by"] = user or os.environ.get("USER", "unknown")
    _write(settings)
    return settings


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("show")
    set_parser = sub.add_parser("set")
    set_parser.add_argument("key", choices=list(FACTORY_DEFAULTS))
    set_parser.add_argument("value")
    set_parser.add_argument("--user")
    reset_parser = sub.add_parser("reset")
    reset_parser.add_argument("--user")
    args = parser.parse_args()
    if args.command == "set":
        settings = set_default(args.key, args.value, args.user)
    elif args.command == "reset":
        settings = reset(args.user)
    else:
        settings = load()
    print(json.dumps(settings, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
