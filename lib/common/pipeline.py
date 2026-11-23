"""What every model pipeline shares: the CSV column contract, checkpoints and the metrics file."""

import json
import os

import torch

from . import coords
from .utils import json_default

CSV_SUFFIXES = ("pred", "true", "gradcam", "gradcam_energy", "shapcam", "shapcam_energy")
SALIENCY_KEYS = {
    "gradcam": "cam",
    "gradcam_energy": "cam_energy",
    "shapcam": "shap",
    "shapcam_energy": "shap_energy",
}
CHECKPOINT_FORMAT = "lib_v2"


def save_checkpoint(path, state_dict, **meta):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(dict(format=CHECKPOINT_FORMAT, state_dict=state_dict, **meta), path)


def read_checkpoint(path):
    """(state_dict, meta) of a checkpoint written by save_checkpoint."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"No checkpoint at {path}. Train once first.")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not (isinstance(ckpt, dict) and ckpt.get("format") == CHECKPOINT_FORMAT):
        raise ValueError(f"{path} is not a {CHECKPOINT_FORMAT} checkpoint")
    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    return ckpt["state_dict"], meta


class ModelPipeline:
    """Subclasses set name, pred_key, true_key and implement explain, source_order, metrics_summary.

    self.spec (registry.ModelSpec) decides the CSV prefix, e.g. segmentation_trans_pred.
    """

    name = None
    pred_key = None
    true_key = None

    def symmetry(self):
        return coords.get(self.spec.coord_system).symmetry

    def explain(self):
        raise NotImplementedError

    def source_order(self, values):
        """Per-hit values in table order -> one value per source CSV row."""
        raise NotImplementedError

    def metrics_summary(self):
        raise NotImplementedError

    def surrogate_data(self):
        """distill.surrogate.SurrogateData with the task's physics features."""
        raise NotImplementedError

    def per_hit_outputs(self):
        """{pred_key, true_key} per hit; the explanations fall back to explain()."""
        if self.saliency is None:
            self.explain()
        return self.saliency

    def csv_columns(self, suffixes=CSV_SUFFIXES):
        keys = {"pred": self.pred_key, "true": self.true_key, **SALIENCY_KEYS}
        if self.saliency is None and set(suffixes) <= {"pred", "true"}:
            values = self.per_hit_outputs()
        else:
            if self.saliency is None:
                self.explain()
            values = self.saliency
        return {
            f"{self.spec.key}_{suffix}": self.source_order(values[keys[suffix]])
            for suffix in suffixes
        }

    def save_metrics(self):
        summary = dict(
            model=self.spec.key,
            task=self.spec.task,
            coord_system=self.spec.coord_system,
            checkpoint=self.checkpoint,
            **self.metrics_summary(),
        )
        path = os.path.join(self.out_dir, "metrics.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2, default=json_default)
        print(f"Metrics: {path}")
        return summary
