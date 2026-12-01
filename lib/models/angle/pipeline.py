"""Data, training/loading, validation, explanations, figures and CSV columns of one model."""

import gc
import os

import numpy as np
import torch

from ...common import coords, datasets
from ...common.detector_views import save_detector_views
from ...common.pipeline import SALIENCY_KEYS, ModelPipeline, read_checkpoint, save_checkpoint
from ...common.shared_hits import separate_shared_hits
from ...common.splits import validation_events
from ...common.utils import print_metrics_table, seed_everything
from ...common.voxels import coordinate_grids, voxelize
from ...distill.features import particle_features
from ...distill.surrogate import SurrogateData
from ...registry import ModelSpec
from . import config as cfg
from .data import (
    ParticleHitTable,
    VoxelStore,
    assert_linear_energy_channel,
    build_batches,
    build_features,
    compute_training_stats,
)
from .explain import collect_detector_saliency
from .metrics import compute_angle_metrics, evaluate, geometric_baselines
from .model import AngleCNN3D
from .plots import save_angle_maps_3d, save_cam_comparison_3d, save_regression_summary
from .training import fit


def model_settings():
    return dict(
        base=cfg.BASE_CH,
        mid=cfg.MID_CH,
        bottleneck=cfg.BOT_CH,
        context_dim=cfg.CONTEXT_DIM,
        grid_size=cfg.GRID_SIZE,
    )


def _build_model(model_kwargs, stats):
    return AngleCNN3D(
        theta_v_mean=stats["theta_v_mean"], theta_v_std=stats["theta_v_std"], **model_kwargs
    )


class Pipeline(ModelPipeline):
    name = "angle"
    label = "AngleCNN3D"
    pred_key = "angle_pred"
    true_key = "angle_true"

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
        self.spec = ModelSpec("angle", coord_system)
        self.label = f"AngleCNN3D ({coord_system})"
        self.grid_size = cfg.GRID_SIZE if train else meta["model_kwargs"]["grid_size"]

        columns = (
            cfg.REQUIRED_COLUMNS
            + (cfg.TIME_COLUMNS if cfg.USE_TIME_CHANNEL else [])
            + list(coords.get(coord_system).columns)
        )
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
        self.table = ParticleHitTable(df)
        del df
        gc.collect()
        self.store = VoxelStore(self.table, self.grid_size, cfg.LIMIT).to_device(device)
        is_val = split.loc[self.table.combined_events].to_numpy()
        particle_is_val = is_val[self.table.particle_combined_local]
        self.val_ids = np.nonzero(particle_is_val)[0]
        self.train_ids = np.nonzero(~particle_is_val)[0]
        print(
            f"[{self.spec.key}] single-particle events: train {len(self.train_ids):,}, "
            f"val {len(self.val_ids):,}; coordinates {coords.get(coord_system).columns}"
        )
        self.stats = meta.get("stats") or compute_training_stats(self.store, self.train_ids)
        if train:
            prior = cfg.PRIOR_BY_SYSTEM[coord_system]
            self.model_kwargs = dict(
                model_settings(),
                prior=prior,
                theta_prior=float(self.table.theta[self.train_ids].mean()),
                residual_scale=cfg.RESIDUAL_SCALE_BY_PRIOR[prior],
            )
        else:
            self.model_kwargs = meta["model_kwargs"]
        self.coord_grids = coordinate_grids(self.grid_size, cfg.LIMIT)
        self.baselines = geometric_baselines(self.table, self.store, self.coord_stats)
        self.baseline_metrics = {
            k: compute_angle_metrics(
                self.baselines[k][self.val_ids], self.table.theta[self.val_ids]
            )
            for k in ("centroid_hits", "centroid_voxels", "mean_theta_v")
        }
        self.val_batches = self._batches(self.val_ids, cfg.VAL_BATCH_SIZE, shuffle=False)
        guard = self.store.dense(self.train_ids[: cfg.TRAIN_BATCH_SIZE], VoxelStore.DENSE)
        assert_linear_energy_channel(
            build_features(*guard, self.coord_grids, self.stats), guard[0], self.stats
        )
        del guard
        self.model = _build_model(self.model_kwargs, self.stats).to(device)
        print(f"AngleCNN3D {self.model_kwargs}: {self.model.count_parameters():,} parameters")
        self.history = list(meta.get("history", []))
        self.best_source = None
        self.best_epoch = None
        self.metrics = None
        self.tta_metrics = None
        self.val_order = None
        self.val_pred = None
        self.tta_pred = None
        self.saliency = None
        self.shapcam_diagnostics = None

    def _batches(self, ids, batch_size, shuffle):
        return build_batches(
            self.store,
            self.table,
            ids,
            batch_size,
            shuffle=shuffle,
            seed=cfg.SEED,
            coord_grids=self.coord_grids,
            stats=self.stats,
        )

    def train(self):
        train_batches = self._batches(self.train_ids, cfg.TRAIN_BATCH_SIZE, shuffle=True)
        best, self.history = fit(
            self.model,
            train_batches,
            self.val_batches,
            self.table,
            self.coord_grids,
            self.device,
            self.amp,
            symmetry=self.symmetry(),
        )
        del train_batches
        gc.collect()
        self.model.load_state_dict(best["state"])
        self.best_source, self.best_epoch = (best["source"], best["epoch"])
        save_checkpoint(
            self.checkpoint,
            best["state"],
            task="angle",
            coord_system=self.spec.coord_system,
            model_kwargs=self.model_kwargs,
            stats=self.stats,
            coord_stats=self.coord_stats,
            history=self.history,
            best_source=self.best_source,
            best_epoch=self.best_epoch,
        )
        print(
            f"Best: epoch {best['epoch']}, {best['source']} (val MAE {best['score']:.4f} mrad) -> {self.checkpoint}"
        )

    def load(self):
        if self._loaded_state is None:
            raise RuntimeError("Pipeline was built for training (train=True); nothing to load.")
        self.model.load_state_dict(self._loaded_state)
        self._loaded_state = None
        self.best_source = "loaded_checkpoint"
        print(f"Loaded {self.checkpoint}")

    def _predict_validation(self):
        if self.val_pred is None:
            _, self.val_order, self.val_pred = evaluate(
                self.model, self.val_batches, self.device, self.amp, self.table
            )

    def validate(self):
        self.metrics, self.val_order, self.val_pred = evaluate(
            self.model, self.val_batches, self.device, self.amp, self.table
        )
        rows = [("CNN (plain)", self.metrics)]
        if cfg.USE_TTA_FINAL_EVAL:
            self.tta_metrics, tta_order, self.tta_pred = evaluate(
                self.model,
                self.val_batches,
                self.device,
                self.amp,
                self.table,
                tta_grids=self.coord_grids,
                symmetry=self.symmetry(),
            )
            assert np.array_equal(tta_order, self.val_order)
            rows.append((f"CNN ({len(self.symmetry())}x TTA)", self.tta_metrics))
        rows += [(f"baseline {k}", v) for k, v in self.baseline_metrics.items()]
        print(f"\n=== {self.spec.key}: validation ===")
        print_metrics_table(
            rows,
            (
                "mae_mrad",
                "rmse_mrad",
                "bias_mrad",
                "median_abs_mrad",
                "q68_abs_mrad",
                "q95_abs_mrad",
                "mae_deg",
            ),
        )
        for particle, is_b in (("A", False), ("B", True)):
            sel = self.table.particle_is_b[self.val_order] == is_b
            m = compute_angle_metrics(self.val_pred[sel], self.table.theta[self.val_order][sel])
            print(f"  particle {particle}: n={m['n']}, MAE={m['mae_mrad']:.3f} mrad")
        return self.metrics

    def predictions(self, ids):
        """Plain (no TTA) predictions for the given single-particle events, in order."""
        batches = self._batches(np.asarray(ids), cfg.VAL_BATCH_SIZE, shuffle=False)
        _, order, pred = evaluate(self.model, batches, self.device, self.amp, self.table)
        assert np.array_equal(order, ids)
        return pred

    def per_hit_outputs(self):
        """Prediction and truth per hit, without the explanations."""
        pred = self.predictions(np.arange(self.table.n_events()))
        truth = self.table.theta
        hp = self.table.hit_particle
        return {self.pred_key: pred[hp], self.true_key: truth[hp]}

    def surrogate_data(self):
        names, features = particle_features(self.table, self.store)
        network = self.predictions(np.arange(self.table.n_events()))
        truth = self.table.theta
        return SurrogateData(
            feature_names=names,
            x_train=features[self.train_ids],
            network_train=network[self.train_ids],
            x_val=features[self.val_ids],
            network_val=network[self.val_ids],
            truth_train=truth[self.train_ids],
            truth_val=truth[self.val_ids],
            target_label="predikált beesési szög θ",
            unit="rad",
            description=(
                "Részecskénkénti szurrogát a háló θ-becslésére, a zápor fizikai jellemzőiből "
                "(a modell saját koordináta-keretében)."
            ),
        )

    def explain(self):
        all_batches = self._batches(
            np.arange(self.table.n_events()), cfg.EXPLAIN_BATCH_SIZE, shuffle=False
        )
        self.saliency, _, self.shapcam_diagnostics = collect_detector_saliency(
            self.model, all_batches, self.table, self.store, self.device, self.stats
        )
        del all_batches
        gc.collect()
        return self.saliency

    def visualize(self):
        self._predict_validation()
        save_angle_maps_3d(
            self.model,
            self.val_batches,
            self.device,
            self.table,
            self.store,
            self.baselines,
            self.coord_stats,
            self.out_dir,
            coord_system=self.spec.coord_system,
        )
        save_regression_summary(
            self.val_order,
            self.val_pred,
            self.table,
            self.baselines,
            self.history,
            self.out_dir,
            tta_pred=self.tta_pred,
        )
        if self.saliency is None:
            self.explain()
        per_hit = {k: self.saliency[v] for k, v in SALIENCY_KEYS.items()}
        save_detector_views(
            self.xyz_mm(),
            per_hit,
            self.label,
            "predikált θ",
            self.out_dir,
            self.spec.coord_system,
            energy=self.table.energy,
        )
        save_cam_comparison_3d(
            self.model,
            self.val_batches,
            self.device,
            self.table,
            self.store,
            self.stats,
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
            best_epoch=self.best_epoch,
            validation=self.metrics,
            tta=self.tta_metrics,
            baselines=self.baseline_metrics,
            shapcam=self.shapcam_diagnostics,
            coordinate_standardization=self.coord_stats,
            training_standardization=self.stats,
            config=dict(
                grid_size=self.grid_size,
                limit=cfg.LIMIT,
                epochs=cfg.NUM_EPOCHS,
                model_kwargs=self.model_kwargs,
                parameters=self.model.count_parameters(),
                symmetry=[list(e) for e in self.symmetry()],
                gradcam_mode=cfg.GRADCAM_MODE,
                gradcam_energy_weight_mode=cfg.GRADCAM_ENERGY_WEIGHT_MODE,
                shapcam_permutations=cfg.SHAPCAM_N_PERMUTATIONS,
            ),
            history=self.history,
        )
