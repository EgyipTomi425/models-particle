"""summary.md: one table of every model's validation, distillation and surrogate metrics."""

import json
import os

from .. import registry
from ..common import coords
from ..runner import summary_path

COLUMNS = {
    "segmentation": [
        ("energy_weighted_mae", "E-súlyozott MAE", "{:.4f}"),
        ("overlap_core_mae", "átfedés-mag MAE", "{:.4f}"),
        ("voxel_mae", "voxel MAE", "{:.4f}"),
    ],
    "angle": [
        ("mae_mrad", "MAE (mrad)", "{:.2f}"),
        ("rmse_mrad", "RMSE (mrad)", "{:.2f}"),
        ("bias_mrad", "bias (mrad)", "{:+.2f}"),
    ],
    "energy": [
        ("mae_gev", "MAE (GeV)", "{:.3f}"),
        ("rmse_gev", "RMSE (GeV)", "{:.3f}"),
        ("r2", "R²", "{:.3f}"),
    ],
}


def _fmt(fmt, value):
    return "–" if value is None else fmt.format(value)


def write(path=None, output_dir=None):
    with open(summary_path(output_dir), encoding="utf-8") as f:
        summaries = json.load(f)
    lines = ["# Modellek összefoglalója", ""]
    for task, columns in COLUMNS.items():
        lines += [f"## {registry.TASKS[task]['label']}", ""]
        head = ["modell", "koordináta", "paraméter"]
        head += [label for _, label, _ in columns]
        head += [f"TTA {columns[0][1]}", "szurrogát R²", "szurrogát MAE"]
        lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for system in coords.SYSTEMS:
            spec = registry.ModelSpec(task, system)
            s = summaries.get(spec.key)
            if s is None:
                continue
            val = s.get("validation") or {}
            tta = s.get("tta") or {}
            sur = (s.get("surrogate") or {}).get("fidelity") or {}
            row = [spec.key, system, f"{(s.get('config') or {}).get('parameters', 0):,}"]
            row += [_fmt(fmt, val.get(key)) for key, _, fmt in columns]
            row += [_fmt(columns[0][2], tta.get(columns[0][0]))]
            row += [_fmt("{:.3f}", sur.get("r2")), _fmt("{:.4g}", sur.get("mae"))]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    path = path or os.path.join(output_dir or registry.OUTPUT_DIR, "summary.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Summary table saved: {path}")
    return "\n".join(lines)
