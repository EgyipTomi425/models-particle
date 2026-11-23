"""Cross-model evaluation from the per-hit CSV columns: validation metrics per overlap bin.

The grouped split leaves the validation set with fewer 30 %-overlap events than the full
dataset, so the headline numbers are also reported per overlap bin. Every metric uses the
validation events of common/splits.py only.

segmentation  hit-level energy-weighted MAE of the A fraction (pred aligned to the truth)
angle, energy per-particle MAE (mrad, GeV), one value per single-particle shower
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import registry
from .common import coords
from .common.splits import validation_events
from .common.utils import json_default, show_png
from .distill.surrogate import physical_equation

OVERLAP_GROUPS = ((0, 0), (10, 10), (20, 20), (30, 30), (40, 100))
UNITS = {
    "segmentation": ("E-súlyozott MAE", 1.0),
    "angle": ("MAE (mrad)", 1000.0),
    "energy": ("MAE (GeV)", 1.0),
}


def _group_label(lo, hi):
    return f"{lo}%" if lo == hi else f"{lo}–{hi}%"


def _segmentation_mae(frame, pred):
    err = np.abs(pred - frame["true"].to_numpy()) * frame["energy"].to_numpy()
    per_event = pd.DataFrame(
        {"ev": frame["event_number"].to_numpy(), "err": err, "e": frame["energy"].to_numpy()}
    )
    agg = per_event.groupby("ev")[["err", "e"]].sum()
    return float((agg["err"] / agg["e"].clip(lower=1e-30)).mean())


def _particle_mae(frame, pred, scale):
    particles = pd.DataFrame(
        {
            "ev": frame["event_number"].to_numpy(),
            "p": frame["particle_origin"].to_numpy(),
            "pred": pred,
            "true": frame["true"].to_numpy(),
        }
    ).groupby(["ev", "p"]).first()
    return float(np.abs(particles["pred"] - particles["true"]).mean() * scale)


def evaluate(df, columns, val_fraction=0.2, seed=42):
    """{model key: {"all": mae, "<overlap group>": mae, "n_events": ...}} on validation events."""
    is_val = validation_events(df, val_fraction, seed)
    hit_val = is_val.reindex(df["event_number"].to_numpy()).to_numpy().astype(bool)
    base = df.loc[hit_val, ["event_number", "overlap", "energy", "particle_origin"]]
    base = base.reset_index(drop=True)
    base = base[base["particle_origin"].isin(["A", "B"])]
    rows = base.index.to_numpy()
    val_positions = np.flatnonzero(hit_val)[rows]
    results = {}
    for spec in registry.all_specs():
        pred_key = f"{spec.key}_pred"
        true_key = f"{spec.key}_true"
        if pred_key not in columns or true_key not in columns:
            continue
        frame = base.copy()
        frame["true"] = columns[true_key][val_positions]
        pred = columns[pred_key][val_positions]
        label, scale = UNITS[spec.task]

        def mae(sel):
            if spec.task == "segmentation":
                return _segmentation_mae(frame[sel], pred[sel])
            return _particle_mae(frame[sel], pred[sel], scale)

        everything = np.ones(len(frame), dtype=bool)
        entry = {"all": mae(everything), "metric": label}
        overlap = frame["overlap"].to_numpy()
        for lo, hi in OVERLAP_GROUPS:
            sel = (overlap >= lo) & (overlap <= hi)
            if sel.any():
                group = _group_label(lo, hi)
                entry[group] = mae(sel)
                entry[f"n_events_{group}"] = int(frame.loc[sel, "event_number"].nunique())
        results[spec.key] = entry
    return results


def save_figure(results, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(21, 6))
    systems = list(coords.SYSTEMS)
    groups = ["all"] + [_group_label(lo, hi) for lo, hi in OVERLAP_GROUPS]
    x = np.arange(len(groups))
    width = 0.26
    for ax, task in zip(axes, registry.TASKS):
        for k, system in enumerate(systems):
            key = registry.ModelSpec(task, system).key
            if key not in results:
                continue
            values = [results[key].get(g, np.nan) for g in groups]
            ax.bar(x + (k - 1) * width, values, width, label=system, color=f"C{k}")
        ax.set_xticks(x)
        ax.set_xticklabels(["összes"] + groups[1:])
        ax.set_xlabel("átfedési bin")
        ax.set_ylabel(UNITS[task][0])
        if task == "angle":
            ax.set_yscale("log")  # absolute (~2 mrad) and trans/local (~30-60 mrad) side by side
        ax.set_title(registry.TASKS[task]["label"], fontsize=11)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Validációs hiba koordináta-rendszerenként és átfedési binenként")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Evaluation figure saved: {out_path}")
    show_png(out_path)


def write(df, columns, out_dir=None):
    out_dir = out_dir or os.path.join(registry.OUTPUT_DIR, "evaluation")
    os.makedirs(out_dir, exist_ok=True)
    results = evaluate(df, columns)
    with open(os.path.join(out_dir, "overlap_breakdown.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=json_default)
    groups = ["all"] + [_group_label(lo, hi) for lo, hi in OVERLAP_GROUPS]
    lines = ["# Validáció átfedési binenként", ""]
    for task in registry.TASKS:
        lines += [f"## {registry.TASKS[task]['label']} — {UNITS[task][0]}", ""]
        header = "| modell | " + " | ".join(["összes"] + groups[1:]) + " |"
        lines += [header, "|" + "---|" * (len(groups) + 1)]
        for key, entry in results.items():
            if key.startswith(task):
                fmt = "{:.4f}" if task == "segmentation" else "{:.3f}"
                cells = [fmt.format(entry[g]) if g in entry else "–" for g in groups]
                lines.append(f"| {key} | " + " | ".join(cells) + " |")
        counts = next((e for k, e in results.items() if k.startswith(task)), {})
        n_events = ", ".join(f"{g}: {counts.get('n_events_' + g, 0)}" for g in groups[1:])
        lines += ["", f"validációs események: {n_events}", ""]
    with open(os.path.join(out_dir, "overlap_breakdown.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    save_figure(results, os.path.join(out_dir, "overlap_breakdown.png"))
    print(f"Evaluation saved: {out_dir}")
    return results


def write_surrogates(summaries, out_dir=None):
    """surrogates.md/json: fidelity of the surrogate trees and the PySR formulas."""
    out_dir = out_dir or os.path.join(registry.OUTPUT_DIR, "evaluation")
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for spec in registry.all_specs():
        sur = (summaries.get(spec.key) or {}).get("surrogate") or {}
        if not sur:
            continue
        pysr = sur.get("pysr") or {}
        if pysr.get("equation") and not pysr.get("equation_physical"):
            pysr["equation_physical"] = physical_equation(pysr["equation"], pysr["feature_scale"])
        rows.append(
            dict(
                model=spec.key,
                tree_r2=sur["fidelity"]["r2"],
                tree_mae=sur["fidelity"]["mae"],
                tree_on_truth_mae=sur["tree_on_truth_vs_truth"]["mae"],
                network_mae=sur["network_vs_truth"]["mae"],
                top_features=[f for f, w in sur["feature_importance"][:3] if w > 0.01],
                pysr_equation=pysr.get("equation_physical"),
                pysr_r2=(pysr.get("fidelity") or {}).get("r2"),
            )
        )
    with open(os.path.join(out_dir, "surrogates.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    dash = lambda template, value: "–" if value is None else template.format(value)
    lines = [
        "# Lepárlás: szurrogát döntési fák (mélység 4) és PySR-képletek",
        "",
        "A hűség a háló saját predikcióihoz mért R² a validációs eseményeken. A „fa az igazságra” "
        "ugyanez a fa közvetlenül az igazságra illesztve, ez a fa kapacitásának korlátja. A PySR-"
        "képletek a jellemzők saját egységeiben vannak: energia GeV-ben, hossz mm-ben (a "
        "szegmentációnál standardizált voxelegységben), szög radiánban.",
        "",
        "| modell | fa R² | fa MAE (a hálóhoz) | háló MAE | fa az igazságra, MAE "
        "| legfontosabb jellemzők | PySR-képlet | PySR R² |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['tree_r2']:.3f} | {r['tree_mae']:.4g} | {r['network_mae']:.4g} "
            f"| {r['tree_on_truth_mae']:.4g} | {', '.join(r['top_features'])} "
            f"| `{r['pysr_equation'] or '–'}` | {dash('{:.3f}', r['pysr_r2'])} |"
        )
    path = os.path.join(out_dir, "surrogates.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Surrogate report saved: {path}")
    return rows
