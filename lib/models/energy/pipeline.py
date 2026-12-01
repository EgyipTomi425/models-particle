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
from ...common.voxels import voxelize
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
from .metrics import (
    calorimetric_baselines,
    compute_energy_metrics,
    evaluate,
    print_rounded_accuracy,
)
from .model import ParticleCNNTransformer
from .plots import (
    save_cam_comparison_3d,
    save_energy_maps_3d,
    save_mape_per_bin,
    save_momentum_density_plot,
    save_regression_summary,
    save_rmse_per_bin,
)
from .training import fit


class Pipeline(ModelPipeline):
    name = "energy"
    label = "Energia-transformer"
    pred_key = "energy_pred"
    true_key = "energy_true"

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
        self.amp_dtype = torch.bfloat16 if cfg.AMP_DTYPE == "bfloat16" else torch.float16
        self._loaded_state, meta = (None, {}) if train else read_checkpoint(checkpoint)
        if train:
            self.model_cfg = dict(
                cfg.MODEL_CFG,
                grid_size=cfg.GRID_SIZE,
                hit_slots=cfg.HIT_SLOTS_BY_SYSTEM[coord_system],
                hit_features=4 if cfg.USE_TIME_FEATURE else 3,
            )
        else:
            coord_system = meta["coord_system"]
            self.model_cfg = meta["model_kwargs"]
        self.checkpoint_meta = meta
        self.spec = ModelSpec("energy", coord_system)
        self.grid_size = self.model_cfg["grid_size"]
        self.label = f"Energia-transformer ({coord_system})"

        columns = (
            cfg.REQUIRED_COLUMNS
            + (cfg.TIME_COLUMNS if cfg.USE_TIME_FEATURE else [])
            + list(coords.get(coord_system).columns)
            + [c for c in cfg.OPTIONAL_COLUMNS if c in df.columns]
        )
        if cfg.SEPARATE_SHARED_HITS:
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
        is_val = split.loc[self.table.combined_events].to_numpy()
        particle_is_val = is_val[self.table.particle_combined_local]
        self.val_ids = np.nonzero(particle_is_val)[0]
        self.train_ids = np.nonzero(~particle_is_val)[0]
        self.hit_scale = meta.get("hit_scale") or float(
            self.table.energy[~particle_is_val[self.table.hit_particle]].std()
        )
        self.store = VoxelStore(
            self.table,
            self.grid_size,
            cfg.LIMIT,
            n_slots=self.model_cfg["hit_slots"],
            hit_scale=self.hit_scale,
        ).to_device(device)
        print(
            f"[{self.spec.key}] single-particle events: train {len(self.train_ids):,}, "
            f"val {len(self.val_ids):,}; coordinates {coords.get(coord_system).columns}"
        )
        self.stats = compute_training_stats(self.store, self.train_ids)
        self.baselines, self.baseline_coefficients = calorimetric_baselines(
            self.table, self.train_ids
        )
        self.baseline_metrics = {
            k: compute_energy_metrics(
                self.baselines[k][self.val_ids], self.table.momentum[self.val_ids]
            )
            for k in ("linear_Etot", "quadratic_Etot", "linear_Etot_nhits")
        }
        self.val_batches = build_batches(
            self.store, self.table, self.val_ids, cfg.VAL_BATCH_SIZE, shuffle=False, seed=cfg.SEED
        )
        (guard,) = self.store.dense(self.train_ids[: cfg.TRAIN_BATCH_SIZE], ("energy",))
        assert_linear_energy_channel(build_features(guard), guard)
        del guard
        self.model = ParticleCNNTransformer(**self.model_cfg).to(device)
        if train and self.model.calo_context:
            self._set_calo_stats()
        print(f"ParticleCNNTransformer parameters: {self.model.count_parameters():,}")
        self.history = []
        self.best_source = None
        self.best_epoch = None
        self.metrics = None
        self.tta_metrics = None
        self.val_order = None
        self.val_pred = None
        self.tta_pred = None
        self.rmse_per_bin = None
        self.mape_per_bin = None
        self.saliency = None
        self.shapcam_diagnostics = None

    def _set_calo_stats(self):
        feats = []
        for start in range(0, len(self.train_ids), 4096):
            (energy,) = self.store.dense(self.train_ids[start : start + 4096], ("energy",))
            energy = build_features(energy)
            feats.append(ParticleCNNTransformer.calo_features(energy))
        feats = torch.cat(feats).double()
        self.model.set_calo_stats(
            feats.mean(dim=0).float(),
            feats.std(dim=0).clamp_min(1e-6).float(),
            float(self.table.momentum[self.train_ids].mean()),
        )

    def train(self):
        train_batches = build_batches(
            self.store,
            self.table,
            self.train_ids,
            cfg.TRAIN_BATCH_SIZE,
            shuffle=True,
            seed=cfg.SEED,
        )
        best, self.history = fit(
            self.model,
            train_batches,
            self.val_batches,
            self.table,
            self.device,
            self.amp,
            self.amp_dtype,
            symmetry=self.symmetry(),
        )
        del train_batches
        gc.collect()
        self.model.load_state_dict(best["state"])
        self.best_source, self.best_epoch = (best["source"], best["epoch"])
        save_checkpoint(
            self.checkpoint,
            best["state"],
            task="energy",
            coord_system=self.spec.coord_system,
            model_kwargs=self.model_cfg,
            stats=self.stats,
            coord_stats=self.coord_stats,
            hit_scale=self.hit_scale,
            history=self.history,
            best_source=self.best_source,
            best_epoch=self.best_epoch,
        )
        print(
            f"Best: epoch {best['epoch']}, {best['source']} (val MAE {best['score']:.4f} GeV) -> {self.checkpoint}"
        )

    def load(self):
        if self._loaded_state is None:
            raise RuntimeError("Pipeline was built for training (train=True); nothing to load.")
        self.model.load_state_dict(self._loaded_state)
        self._loaded_state = None
        self.history = self.checkpoint_meta["history"]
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
        rows = [("CNN+Transformer (plain)", self.metrics)]
        if cfg.USE_TTA_FINAL_EVAL:
            self.tta_metrics, tta_order, self.tta_pred = evaluate(
                self.model,
                self.val_batches,
                self.device,
                self.amp,
                self.table,
                tta=True,
                symmetry=self.symmetry(),
            )
            assert np.array_equal(tta_order, self.val_order)
            rows.append((f"CNN+Transformer ({len(self.symmetry())}x TTA)", self.tta_metrics))
        rows += [(f"baseline {k}", v) for k, v in self.baseline_metrics.items()]
        print(f"\n=== {self.spec.key}: validation ===")
        print_metrics_table(
            rows,
            (
                "mae_gev",
                "rmse_gev",
                "bias_gev",
                "median_abs_gev",
                "q68_abs_gev",
                "q95_abs_gev",
                "mape_pct",
                "r2",
            ),
        )
        true = self.table.momentum[self.val_order]
        for particle, is_b in (("A", False), ("B", True)):
            sel = self.table.particle_is_b[self.val_order] == is_b
            m = compute_energy_metrics(self.val_pred[sel], true[sel])
            print(f"  particle {particle}: n={m['n']}, MAE={m['mae_gev']:.4f} GeV")
        if self.table.overlap is not None:
            overlap = self.table.overlap[self.val_order]
            for lo, hi in ((0, 0), (10, 10), (20, 20), (30, 30), (40, 100)):
                sel = (overlap >= lo) & (overlap <= hi)
                if sel.any():
                    m = compute_energy_metrics(self.val_pred[sel], true[sel])
                    label = f"{lo}" if lo == hi else f"{lo}-{hi}"
                    print(
                        f"  overlap {label:>6}%: n={m['n']}, MAE={m['mae_gev']:.4f} GeV, bias={m['bias_gev']:+.4f} GeV"
                    )
        return self.metrics

    def predictions(self, ids):
        """Plain (no TTA) predictions for the given single-particle events, in order."""
        batches = build_batches(
            self.store,
            self.table,
            np.asarray(ids),
            cfg.VAL_BATCH_SIZE,
            shuffle=False,
            seed=cfg.SEED,
        )
        _, order, pred = evaluate(self.model, batches, self.device, self.amp, self.table)
        assert np.array_equal(order, ids)
        return pred

    def per_hit_outputs(self):
        """Prediction and truth per hit, without the explanations."""
        pred = self.predictions(np.arange(self.table.n_events()))
        truth = self.table.momentum
        hp = self.table.hit_particle
        return {self.pred_key: pred[hp], self.true_key: truth[hp]}

    def surrogate_data(self):
        names, features = particle_features(self.table, self.store)
        network = self.predictions(np.arange(self.table.n_events()))
        truth = self.table.momentum
        return SurrogateData(
            feature_names=names,
            x_train=features[self.train_ids],
            network_train=network[self.train_ids],
            x_val=features[self.val_ids],
            network_val=network[self.val_ids],
            truth_train=truth[self.train_ids],
            truth_val=truth[self.val_ids],
            target_label="predikált impulzus",
            unit="GeV",
            description=(
                "Részecskénkénti szurrogát a háló impulzusbecslésére, a zápor fizikai "
                "jellemzőiből (a modell saját koordináta-keretében)."
            ),
        )

    def explain(self):
        all_batches = build_batches(
            self.store,
            self.table,
            np.arange(self.table.n_events()),
            cfg.EXPLAIN_BATCH_SIZE,
            shuffle=False,
            seed=cfg.SEED,
        )
        self.saliency, _, self.shapcam_diagnostics = collect_detector_saliency(
            self.model, all_batches, self.table, self.store, self.device
        )
        del all_batches
        gc.collect()
        return self.saliency

    def visualize(self):
        self._predict_validation()
        save_energy_maps_3d(
            self.model, self.val_batches, self.device, self.table, self.store, self.out_dir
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
        true = self.table.momentum[self.val_order]
        print_rounded_accuracy(true, self.val_pred)
        save_momentum_density_plot(true, self.val_pred, self.out_dir)
        self.rmse_per_bin = save_rmse_per_bin(true, self.val_pred, self.out_dir)
        self.mape_per_bin = save_mape_per_bin(true, self.val_pred, self.out_dir)
        if self.saliency is None:
            self.explain()
        per_hit = {k: self.saliency[v] for k, v in SALIENCY_KEYS.items()}
        save_detector_views(
            self.xyz_mm(),
            per_hit,
            self.label,
            "predikált impulzus",
            self.out_dir,
            self.spec.coord_system,
            energy=self.table.energy,
        )
        save_cam_comparison_3d(
            self.model, self.val_batches, self.device, self.table, self.store, self.out_dir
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
            baseline_coefficients=self.baseline_coefficients,
            rmse_per_gev_bin=self.rmse_per_bin,
            mape_per_gev_bin=self.mape_per_bin,
            shapcam=self.shapcam_diagnostics,
            coordinate_standardization=self.coord_stats,
            training_energy_stats=self.stats,
            config=dict(
                grid_size=self.grid_size,
                limit=cfg.LIMIT,
                epochs=cfg.NUM_EPOCHS,
                model_cfg=self.model_cfg,
                parameters=self.model.count_parameters(),
                symmetry=[list(e) for e in self.symmetry()],
                hit_scale=self.hit_scale,
                separate_shared_hits=bool(cfg.SEPARATE_SHARED_HITS),
                gradcam_mode=cfg.GRADCAM_MODE,
                gradcam_layer=cfg.GRADCAM_LAYER,
                gradcam_energy_weight_mode=cfg.GRADCAM_ENERGY_WEIGHT_MODE,
                shapcam_permutations=cfg.SHAPCAM_N_PERMUTATIONS,
                shapcam_block=cfg.SHAPCAM_BLOCK,
            ),
            history=self.history,
        )
