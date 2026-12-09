"""Interpretable surrogates of a trained network ("lepárlás", as in Robi's XGBoost/GNN notebooks).

A depth-limited regression tree, and optionally a PySR formula, is fitted to the network's
own predictions from a handful of physics features. Fidelity (R², MAE against the network,
on held-out events) says how much of the network's behaviour the surrogate captures; the
same tree fitted directly to the truth shows how much of the gap is capacity rather than
distillation.

Every Pipeline provides surrogate_data() -> SurrogateData with its task's features.
"""

import json
import os
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..common.utils import json_default, show_png


@dataclass
class SurrogateData:
    feature_names: list
    x_train: np.ndarray
    network_train: np.ndarray
    x_val: np.ndarray
    network_val: np.ndarray
    truth_train: np.ndarray
    truth_val: np.ndarray
    target_label: str
    unit: str
    description: str


def _scores(pred, reference):
    from sklearn.metrics import mean_absolute_error, r2_score

    return dict(
        r2=float(r2_score(reference, pred)), mae=float(mean_absolute_error(reference, pred))
    )


def physical_equation(equation, feature_scale, digits=4, tidy=False):
    """A PySR formula of standardized variables rewritten in the features' own units.

    tidy: real-valued symbols in the simplification (log(exp(x)) = x, sqrt(x**2) = |x|) and every number rounded to
    `digits` significant digits, also inside functions (sympy.N alone leaves some at full precision)."""
    import sympy

    symbols = {name: sympy.Symbol(name, real=True) if tidy else sympy.Symbol(name) for name in feature_scale}
    expr = sympy.sympify(equation, locals=symbols)
    expr = expr.subs({symbols[n]: symbols[n] / scale for n, scale in feature_scale.items()})
    expr = sympy.N(sympy.simplify(expr), digits)
    if tidy:
        expr = expr.xreplace({f: sympy.Float(f, digits) for f in expr.atoms(sympy.Float)})
    return str(expr)


def fit_tree(data, max_depth, seed=42):
    from sklearn.tree import DecisionTreeRegressor

    tree = DecisionTreeRegressor(max_depth=max_depth, min_samples_leaf=50, random_state=seed)
    tree.fit(data.x_train, data.network_train)
    direct = DecisionTreeRegressor(max_depth=max_depth, min_samples_leaf=50, random_state=seed)
    direct.fit(data.x_train, data.truth_train)
    pred = tree.predict(data.x_val)
    importance = sorted(
        zip(data.feature_names, tree.feature_importances_.tolist()), key=lambda t: -t[1]
    )
    return tree, dict(
        max_depth=max_depth,
        fidelity=_scores(pred, data.network_val),
        surrogate_vs_truth=_scores(pred, data.truth_val),
        network_vs_truth=_scores(data.network_val, data.truth_val),
        tree_on_truth_vs_truth=_scores(direct.predict(data.x_val), data.truth_val),
        feature_importance=importance,
    )


def fit_pysr(data, n_samples=5000, niterations=40, seed=42, return_pred=False):
    """return_pred: also the formula's predictions on data.x_val (key 'pred', a numpy array; not JSON)."""
    from pysr import PySRRegressor

    rng = np.random.default_rng(seed)
    take = rng.choice(len(data.x_train), size=min(n_samples, len(data.x_train)), replace=False)
    scale = np.maximum(np.abs(data.x_train[take]).std(axis=0), 1e-12)
    model = PySRRegressor(
        niterations=niterations,
        populations=15,
        maxsize=20,
        parsimony=0.001,
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["sqrt", "square", "log", "exp"],
        nested_constraints={"exp": {"exp": 0}, "square": {"square": 0}, "log": {"log": 0}},
        model_selection="best",
        progress=False,
        verbosity=0,
        random_state=seed,
        deterministic=True,
        parallelism="serial",
        # the hall-of-fame files go to a temporary folder that is deleted afterwards
        temp_equation_file=True,
        delete_tempfiles=True,
    )
    names = [n.replace(" ", "_") for n in data.feature_names]
    model.fit(data.x_train[take] / scale, data.network_train[take], variable_names=names)
    pred = model.predict(data.x_val / scale)
    feature_scale = dict(zip(names, scale.tolist()))
    out = dict(
        equation=str(model.sympy()),
        equation_physical=physical_equation(str(model.sympy()), feature_scale),
        note="equation: features divided by their training std (feature_scale); "
        "equation_physical: the same formula in the features' own units",
        feature_scale=feature_scale,
        fidelity=_scores(pred, data.network_val),
        surrogate_vs_truth=_scores(pred, data.truth_val),
        hall_of_fame=model.equations_[["complexity", "loss", "equation"]].to_dict("records"),
    )
    if return_pred:
        out["pred"] = pred
    return out


def save_tree_figure(tree, data, report, title, out_path):
    from sklearn.tree import plot_tree

    fig = plt.figure(figsize=(26, 11))
    ax = fig.add_subplot(1, 1, 1)
    plot_tree(
        tree,
        feature_names=data.feature_names,
        filled=True,
        rounded=True,
        fontsize=9,
        precision=3,
        ax=ax,
    )
    fid = report["fidelity"]
    ax.set_title(
        f"{title}\nSzurrogát döntési fa (mélység {report['max_depth']}) — cél: {data.target_label}; "
        f"hűség a hálóhoz (val): R² = {fid['r2']:.3f}, MAE = {fid['mae']:.4g} {data.unit}",
        fontsize=13,
    )
    fig.savefig(out_path, dpi=110, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Surrogate tree saved: {out_path}")
    show_png(out_path)


def distill_surrogate(pipeline, out_dir, max_depth=4, pysr=False):
    """Fit, report and save the surrogates of a trained pipeline; returns the report dict."""
    from sklearn.tree import export_text
    import joblib

    os.makedirs(out_dir, exist_ok=True)
    data = pipeline.surrogate_data()
    tree, report = fit_tree(data, max_depth)
    report.update(
        model=pipeline.spec.key,
        target=data.target_label,
        unit=data.unit,
        description=data.description,
        features=data.feature_names,
        n_train=int(len(data.x_train)),
        n_val=int(len(data.x_val)),
        rules=export_text(tree, feature_names=list(data.feature_names), decimals=4),
    )
    figure = os.path.join(out_dir, "surrogate_tree.png")
    save_tree_figure(tree, data, report, pipeline.label, figure)
    joblib.dump(tree, os.path.join(out_dir, "surrogate_tree.joblib"))
    if pysr:
        try:
            report["pysr"] = fit_pysr(data)
        except Exception as exc:  # PySR needs a working Julia backend
            report["pysr"] = dict(error=f"{type(exc).__name__}: {exc}")
    path = os.path.join(out_dir, "surrogate.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=json_default)
    fid, direct = report["fidelity"], report["tree_on_truth_vs_truth"]
    print(
        f"[{pipeline.spec.key}] surrogate tree depth {max_depth}: fidelity R² {fid['r2']:.3f} "
        f"(MAE {fid['mae']:.4g} {data.unit}); vs truth MAE {report['surrogate_vs_truth']['mae']:.4g}, "
        f"network {report['network_vs_truth']['mae']:.4g}, same tree fitted on truth "
        f"{direct['mae']:.4g} -> {path}"
    )
    if "pysr" in report and "equation" in report["pysr"]:
        print(f"  PySR: {report['pysr']['equation']}  (R² {report['pysr']['fidelity']['r2']:.3f})")
    return report
