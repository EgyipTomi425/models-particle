"""Data, training/loading, validation, explanations, figures and CSV columns of one model."""

import gc
import os

import numpy as np

from ...common import coords, datasets
from ...common.detector_views import save_detector_views
from ...common.pipeline import SALIENCY_KEYS, ModelPipeline, read_checkpoint, save_checkpoint
from ...common.shared_hits import separate_shared_hits
from ...common.splits import validation_events
from ...common.utils import seed_everything, show_png
from ...common.voxels import coordinate_grids, voxelize
from ...registry import ModelSpec
from . import config as cfg
from .data import HitTable, VoxelTable, assert_linear_energy_channel
from .explain import collect_detector_saliency
from .metrics import evaluate, evaluate_with_tta, selection_score
from .model import FractionResUNet3D
from .plots import save_cam_comparison_3d, save_fraction_maps_3d
from .surrogate import surrogate_data
from .training import fit


def model_settings(coord_system):
    return dict(
        base=cfg.BASE_CH,
        mid=cfg.MID_CH,
        bottleneck=cfg.BOT_CH,
        grid_size=cfg.GRID_SIZE,
        hit_slots=cfg.HIT_SLOTS_BY_SYSTEM[coord_system],
        hit_features=VoxelTable.N_HIT_FEATURES,
        hit_channels=cfg.HIT_CHANNELS,
        hit_hidden=cfg.HIT_HIDDEN,
        particle_queries=cfg.PARTICLE_QUERIES_BY_SYSTEM[coord_system],
    )


class Pipeline(ModelPipeline):
    name = "segmentation"
    label = "FractionResUNet3D"
    pred_key = "voxel_fA_pred"
    true_key = "voxel_fA_true"

    def __init__(
        self,
        df,
        device,
        checkpoint,
        out_dir,
        train=False,
        coord_system="absolute",
        source_csv_paths=None,
    ):
        seed_everything(cfg.SEED)
        self.device = device
        self.checkpoint = checkpoint
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.amp = bool(cfg.USE_AMP and device.type == "cuda")
        self._loaded_state, meta = (None, {}) if train else read_checkpoint(checkpoint)
        if not train:
            coord_system = meta["coord_system"]
        self.spec = ModelSpec("segmentation", coord_system)
        self.model_kwargs = model_settings(coord_system) if train else meta["model_kwargs"]
        self.grid_size = self.model_kwargs["grid_size"]
        self.subvoxel_offsets = (
            cfg.SUBVOXEL_OFFSETS_BY_SYSTEM[coord_system] if train else meta["subvoxel_offsets"]
        )
        self.label = f"FractionResUNet3D ({coord_system})"

        columns = cfg.REQUIRED_COLUMNS + list(coords.get(coord_system).columns)
        if cfg.SEPARATE_SHARED_HITS:
            columns += cfg.SPLIT_COLUMNS
            columns += [c for c in ("source_event_A", "source_event_B") if c in df.columns]
        missing = [c for c in columns if c not in df.columns]
        if missing:
            raise KeyError(f"Missing columns: {missing}")
        split = validation_events(df, cfg.VAL_FRACTION, cfg.SEED)
        df = coords.with_model_coordinates(df[list(dict.fromkeys(columns))], coord_system)
        if cfg.SEPARATE_SHARED_HITS:
            df = separate_shared_hits(df, source_csv_paths or (datasets.SOURCE_V3,))
        self.coord_stats = meta.get("coord_stats") or coords.standardization_stats(df, coord_system)
        df = voxelize(df, self.grid_size, cfg.LIMIT, self.coord_stats)
        self.table = HitTable(df)
        del df
        gc.collect()

        is_val = split.loc[self.table.unique_events].to_numpy()
        rng = np.random.default_rng(cfg.SEED)
        self.val_ids = rng.permutation(np.nonzero(is_val)[0])
        self.train_ids = rng.permutation(np.nonzero(~is_val)[0])
        print(
            f"[{self.spec.key}] events: train {len(self.train_ids):,}, val {len(self.val_ids):,}; "
            f"coordinates {coords.get(coord_system).columns}, sub-voxel offsets "
            f"{'on' if self.subvoxel_offsets else 'off'}"
        )
        train_hits = np.concatenate(
            [self.table.energy[self.table.slice_for(i)] for i in self.train_ids]
        )
        self.hit_scale = meta.get("hit_scale") or float(train_hits.std())
        del train_hits
        self.voxels = VoxelTable(
            self.table,
            self.grid_size,
            cfg.LIMIT,
            self.subvoxel_offsets,
            self.model_kwargs["hit_slots"],
            self.hit_scale,
            device,
        )
        if "energy_stats" in meta:
            self.energy_mean, self.energy_std = meta["energy_stats"]
        else:
            self.energy_mean, self.energy_std = self.voxels.energy_stats(self.train_ids)
        self.coord_grids = coordinate_grids(self.grid_size, cfg.LIMIT)
        self.val_batches = self.voxels.batches(self.val_ids, cfg.VAL_BATCH_SIZE, False, cfg.SEED)
        self.train_batches = (
            self.voxels.batches(self.train_ids, cfg.TRAIN_BATCH_SIZE, True, cfg.SEED)
            if train
            else None
        )
        x, _, e, _, _ = self.voxels.batch(self.train_ids[: cfg.TRAIN_BATCH_SIZE]).dense(
            self.coord_grids, self.energy_mean, self.energy_std
        )
        assert_linear_energy_channel(x, e, self.energy_mean, self.energy_std)
        del x, e
        self.model = FractionResUNet3D(**self.model_kwargs).to(device)
        print(f"FractionResUNet3D {self.model_kwargs}: {self.model.count_parameters():,} parameters")
        self.history = list(meta.get("history", []))
        self.best_source = None
        self.best_score = None
        self.best_overlap = None
        self.metrics = None
        self.tta_metrics = None
        self.saliency = None
        self.shapcam_diagnostics = None

    def _evaluate(self, tta=False):
        args = (
            self.model,
            self.val_batches,
            self.device,
            self.coord_grids,
            self.energy_mean,
            self.energy_std,
            self.amp,
        )
        return evaluate_with_tta(*args, symmetry=self.symmetry()) if tta else evaluate(*args)

    def _save(self, path, state):
        save_checkpoint(
            path,
            state,
            task="segmentation",
            coord_system=self.spec.coord_system,
            model_kwargs=self.model_kwargs,
            coord_stats=self.coord_stats,
            energy_stats=(self.energy_mean, self.energy_std),
            hit_scale=self.hit_scale,
            subvoxel_offsets=self.subvoxel_offsets,
            history=self.history,
            best_source=self.best_source,
        )

    def train(self):
        best, overlap, self.history = fit(
            self.model,
            self.train_batches,
            self.val_batches,
            self.coord_grids,
            self.energy_mean,
            self.energy_std,
            self.device,
            self.amp,
            symmetry=self.symmetry(),
        )
        self.train_batches = None
        gc.collect()
        self.model.load_state_dict(best["state"])
        self.best_source, self.best_score = (best["source"], best["score"])
        self._save(self.checkpoint, best["state"])
        print(f"Best: {best['source']} (score {best['score']:.5f}) -> {self.checkpoint}")
        self.best_overlap = overlap
        print(f"Lowest overlap_core_mae during training: {overlap}")

    def load(self):
        if self._loaded_state is None:
            raise RuntimeError("Pipeline was built for training (train=True); nothing to load.")
        self.model.load_state_dict(self._loaded_state)
        self._loaded_state = None
        self.best_source = "loaded_checkpoint"
        print(f"Loaded {self.checkpoint}")

    def validate(self):
        self.metrics = self._evaluate()
        self.best_score = selection_score(self.metrics)
        keys = (
            "voxel_mae",
            "voxel_rmse",
            "energy_weighted_mae",
            "overlap_mae",
            "overlap_rmse",
            "overlap_core_mae",
            "overlap_core_rmse",
            "response_abs_err",
        )
        print(f"\n=== {self.spec.key}: validation (score {self.best_score:.5f}) ===")
        if cfg.USE_TTA_FINAL_EVAL:
            self.tta_metrics = self._evaluate(tta=True)
            print(f"{'metric':<24}{'plain':>12}{'TTA':>12}{'change':>12}")
            for key in keys:
                plain_v = self.metrics.get(key, float("nan"))
                tta_v = self.tta_metrics.get(key, float("nan"))
                print(f"{key:<24}{plain_v:>12.5f}{tta_v:>12.5f}{tta_v - plain_v:>+12.5f}")
        else:
            for key in keys:
                print(f"{key:<24}{self.metrics.get(key, float('nan')):>12.5f}")
        return self.metrics

    def surrogate_data(self):
        return surrogate_data(self)

    def explain(self):
        self.saliency, self.shapcam_diagnostics = collect_detector_saliency(
            self.model,
            self.table,
            self.voxels,
            np.arange(self.table.n_events(), dtype=np.int64),
            self.device,
            self.coord_grids,
            self.energy_mean,
            self.energy_std,
        )
        return self.saliency

    def visualize(self):
        save_fraction_maps_3d(
            self.model,
            self.val_batches,
            self.device,
            self.coord_grids,
            self.energy_mean,
            self.energy_std,
            self.out_dir,
        )
        show_png(os.path.join(self.out_dir, "fraction_maps_3d.png"))
        if self.saliency is None:
            self.explain()
        per_hit = {k: self.saliency[v] for k, v in SALIENCY_KEYS.items()}
        save_detector_views(
            self.xyz_mm(),
            per_hit,
            self.label,
            cfg.GRADCAM_TARGET,
            self.out_dir,
            self.spec.coord_system,
            energy=self.table.energy,
        )
        save_cam_comparison_3d(
            self.model,
            self.val_batches,
            self.device,
            self.coord_grids,
            self.energy_mean,
            self.energy_std,
            self.out_dir,
        )

    def xyz_mm(self):
        """Hit positions in mm of the model's own coordinate system."""
        return tuple(
            getattr(self.table, f"{a}_std").astype(np.float64) * self.coord_stats[f"{a}_std"]
            + self.coord_stats[f"{a}_mean"]
            for a in "xyz"
        )

    def source_order(self, values):
        rows = self.table.export_row
        out = np.full(self.table.n_source_rows, np.nan, dtype=np.float64)
        out[self.table.orig_row[rows]] = values[rows]
        return out

    def metrics_summary(self):
        return dict(
            checkpoint_source=self.best_source,
            selection_score=self.best_score,
            validation=self.metrics,
            tta=self.tta_metrics,
            lowest_overlap_core_mae=self.best_overlap,
            shapcam=self.shapcam_diagnostics,
            coordinate_standardization=self.coord_stats,
            energy_standardization=dict(mean=self.energy_mean, std=self.energy_std),
            config=dict(
                grid_size=self.grid_size,
                limit=cfg.LIMIT,
                epochs=cfg.NUM_EPOCHS,
                model_kwargs=self.model_kwargs,
                parameters=self.model.count_parameters(),
                hit_scale=self.hit_scale,
                subvoxel_offsets=self.subvoxel_offsets,
                symmetry=[list(e) for e in self.symmetry()],
                gradcam_mode=cfg.GRADCAM_MODE,
                gradcam_target=cfg.GRADCAM_TARGET,
                gradcam_energy_weight_mode=cfg.GRADCAM_ENERGY_WEIGHT_MODE,
            ),
            history=self.history,
        )
