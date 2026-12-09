"""What the hw#1 (13-channel) momentum and angle networks add to a simple reference: symbolic distillation.

The trained network's outputs are distilled into short formulas (PySR, Cranmer 2023, arXiv:2305.01582), following
the idea of Cranmer et al. 2020 (arXiv:2006.11287): fit the network's input-output behaviour, then measure on held-out
data how much of it the formula keeps. The formula is fitted to the network's *correction* to a simple reference, as
in the hybrid approaches that distil a residual on top of a baseline model:
- momentum: delta = ln p̂ − ln g(E_vis). g(E_vis) is the calibrated visible-energy sum of v3_classic.py; it does not
  depend on the readout;
- polar angle: delta = (θ̂ − θ_geo) in mrad. θ_geo is the network's own input: the polar angle of the shower's energy
  centre, seen from the interaction point.
The features use only what the readout gives: channel energies and the cells' tower positions.
- lgE: log10 of the visible energy E_vis (GeV);
- depth: energy-weighted mean channel position (layers);
- t10: the channel position where the cumulative energy reaches 10 % (layers); a shower-start proxy at channel
  granularity;
- f_tail: energy share of layers 44–59; lg_rho: log10 of E_vis per readout cell (MeV);
- r_rms: transverse rms (mm); d_edge: energy-weighted distance to the nearest position without a tower (towers);
- theta_geo (mrad), and slope (mrad): the energy-weighted fit of the radial cell position against depth.
Leakage corrections are commonly built on the shower start and the energy in the last layers (S. Lu,
arXiv:1201.6260), compensation on the energy density (CALICE, arXiv:1207.4210). These features are offered to the regression;
no physical model is assumed.

Fit and selection, so that the test showers are used only for the final numbers:
- the formula is fitted on `--samples` val showers;
- it is chosen on other val showers, among the Pareto front of PySR: the simplest formula whose mean absolute
  deviation from the network is within `--tolerance` of the best one;
- it is evaluated on all test showers.
Reported (every test number from the printed formula, which reproduces the fitted one within 1e-4 of the target's spread):
- fidelity: R² and MAE of the formula against the network's delta (summary: also R² without the 1 % largest deviations);
- accuracy: σ68 against the truth of the reference, the formula (reference + formula) and the network;
- the share of the network's σ68 gain over the reference that the formula keeps (summary: with a 95 % bootstrap
  interval over the test showers).
The segmentation network is not distilled. Its per-cell decisions depend on the whole event, and the old models'
segmentation surrogates explained none of it (R² about 0, lib/README.md).

The reported settings, a second search, the comparison values and the tables (lib/scripts/v3_run_all.sh, step 12):
    python lib/scripts/v3_symbolic.py --mode baselines --species proton pion electron     # linear, additive, boosted trees
    python lib/scripts/v3_symbolic.py --species SP --loss L1 --maxsize 25 --niterations 200 --populations 30 --samples 20000
    python lib/scripts/v3_symbolic.py --species SP --loss L1 --maxsize 25 --niterations 200 --populations 30 --samples 20000 \
        --seed 7 --tag _seed7
    python lib/scripts/v3_symbolic.py --mode summary       # symbolic_hw1.md, symbolic_hw1_hu.md, symbolic_hw1.csv
The other variants of the protons (squared loss, smaller search, more features, sparse library regression; --tag _iterA,
_iterB, _iterD, _iterF, _sparse, _iterE in step 12) and their comparison on val:
    python lib/scripts/v3_symbolic.py --mode variants      # symbolic_variants_hw1.md / .csv
Output: lib/readout/results/v3/symbolic/<species>_<task>_<readout><tag>.json per search, the tables in lib/readout/results/v3/.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import v3_train as v  # noqa: E402

from lib.distill.surrogate import physical_equation  # noqa: E402

Z_FIRST, PITCH = 3662.4, 20.5
OUT = v.RES / "symbolic"
FEATURE_SETS = {
    "base": {"energy": ["lgE", "depth", "t10", "f_tail", "lg_rho", "r_rms", "d_edge"],
             "angle": ["theta_geo", "slope", "depth", "t10", "r_rms", "lgE", "d_edge"]},
    "plus": {"energy": ["lgE", "depth", "t10", "f_tail", "f_front", "lg_rho", "lg_cells", "r_rms", "d_edge", "inv_edge"],
             "angle": ["theta_geo", "slope", "depth", "t10", "r_rms", "lgE", "d_edge", "inv_edge"]},
    "front": {"energy": ["lgE", "depth", "t10", "f_tail", "f_front", "lg_rho", "lg_cells", "r_rms", "d_edge", "inv_edge"],
              "angle": ["theta_geo", "theta_front", "slope", "depth", "t10", "r_rms", "lgE", "d_edge", "inv_edge"]},
}
FEATURE_SET = "base"
FEATURES = FEATURE_SETS[FEATURE_SET]


def sigma68(x):
    q16, q84 = np.quantile(x, [0.16, 0.84])
    return (q84 - q16) / 2


def features(sp, ids, cuts):
    """Per-shower features from the cells of the showers `ids` (indices of the x-y cache), for the readout `cuts`."""
    d = v.DATA / sp
    ptr = np.load(d / "ptr.npy")
    ix, iy, k, e = (np.load(d / f"{c}.npy", mmap_mode="r") for c in ("ix", "iy", "k", "e"))
    pos = np.load(d / "pos.npy").astype(np.float64)                                   # mm
    C = len(cuts) - 1
    lut = np.repeat(np.arange(C), np.diff(cuts))
    zmid = (cuts[:-1] + cuts[1:]) / 2.0                                                # the networks' channel depth, layers
    n = len(ids)
    cnt = ptr[ids + 1] - ptr[ids]
    rows = np.repeat(ptr[ids] - np.concatenate([[0], np.cumsum(cnt)[:-1]]), cnt) + np.arange(int(cnt.sum()))
    sh = np.repeat(np.arange(n), cnt)
    ee = np.asarray(e[rows], np.float64)
    ch = lut[np.asarray(k[rows], np.int64)]
    jx, jy = np.asarray(ix[rows], np.int64), np.asarray(iy[rows], np.int64)
    x, y = pos[0][jx, jy], pos[1][jx, jy]
    E = np.bincount(sh, ee, n)
    Ec = np.bincount(sh * C + ch, ee, n * C).reshape(n, C)
    depth = (Ec * zmid).sum(1) / E
    cum = np.cumsum(Ec, 1) / E[:, None]
    t10 = zmid[np.argmax(cum >= 0.10, 1)]
    tail = cuts[:-1] >= 44
    ex, ey = np.bincount(sh, ee * x, n) / E, np.bincount(sh, ee * y, n) / E
    r_rms = np.sqrt(np.bincount(sh, ee * ((x - ex[sh]) ** 2 + (y - ey[sh]) ** 2), n) / E)
    cells = np.unique((sh * 112 * 112 + jx * 112 + jy) * C + ch)
    n_cells = np.bincount(cells // (112 * 112 * C), minlength=n)
    theta_geo = np.arctan2(np.hypot(ex, ey), Z_FIRST + depth * PITCH)                # rad, as XYClsZReg
    rr = np.hypot(ex, ey)
    safe = np.where(rr > 0, rr, 1.0)
    ux, uy = np.where(rr > 0, ex / safe, 1.0), np.where(rr > 0, ey / safe, 0.0)
    u = x * ux[sh] + y * uy[sh]                                                        # mm, along the centre's direction
    z = zmid[ch] * PITCH                                                               # mm
    zb, ub = np.bincount(sh, ee * z, n) / E, np.bincount(sh, ee * u, n) / E
    var = np.bincount(sh, ee * (z - zb[sh]) ** 2, n) / E
    cov = np.bincount(sh, ee * (z - zb[sh]) * (u - ub[sh]), n) / E
    slope = np.where(var > 0, cov / np.where(var > 0, var, 1.0), 0.0) * 1e3          # mrad
    d_edge = np.load(v.CK / f"edge_{sp}.npy")[ids]
    # the polar angle of the energy centre of the channels that end at or before layer 10, seen from the interaction point
    fr = (cuts[1:] <= 10)[ch]
    Ef = np.bincount(sh, ee * fr, n)
    has = Ef > 0
    fx = np.where(has, np.bincount(sh, ee * fr * x, n) / np.where(has, Ef, 1), ex)
    fy = np.where(has, np.bincount(sh, ee * fr * y, n) / np.where(has, Ef, 1), ey)
    fz = np.where(has, np.bincount(sh, ee * fr * zmid[ch], n) / np.where(has, Ef, 1), depth)
    theta_front = np.arctan2(np.hypot(fx, fy), Z_FIRST + fz * PITCH)
    f = dict(lgE=np.log10(E), depth=depth, t10=t10, f_tail=Ec[:, tail].sum(1) / E, f_front=Ec[:, cuts[1:] <= 20].sum(1) / E,
             lg_rho=np.log10(E * 1e3 / n_cells), lg_cells=np.log10(n_cells), r_rms=r_rms, d_edge=d_edge, inv_edge=1.0 / d_edge,
             theta_geo=theta_geo * 1e3, theta_front=theta_front * 1e3, slope=slope)
    return f, theta_geo


def load_split(sp, task, ro, split):
    """Features, the network's correction (target), the true correction and the reference of a split; cached in
    lib/cache/v3/symbolic_features (keyed by the feature list)."""
    cache = v.CK / "symbolic_features" / f"{sp}_{task}_{ro}_{split}_{FEATURE_SET}.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=False)
        if list(d["names"]) == FEATURES[task]:
            return dict(X=d["X"], target=d["target"], truth=d["truth"], base=d["base"], z={"truth": d["z_truth"], "out": d["z_out"]})
    out = compute_split(sp, task, ro, split)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, names=np.array(FEATURES[task]), X=out["X"], target=out["target"], truth=out["truth"], base=out["base"],
             z_truth=out["z"]["truth"], z_out=out["z"]["out"])
    return out


def compute_split(sp, task, ro, split):
    cuts = np.concatenate([[0], np.cumsum(v.READOUTS[ro])])
    ev = np.load(v.DATA / sp / "event_number.npy")
    z = np.load(v.RES / sp / f"{task}_{ro}_{split}.npz")
    ids = np.searchsorted(ev, z["event_number"])
    if not np.array_equal(ev[ids], z["event_number"]):
        raise SystemExit(f"{sp} {task} {split}: showers missing from the cache")
    f, theta_geo = features(sp, ids, cuts)
    X = np.stack([f[name] for name in FEATURES[task]], 1)
    if not np.isfinite(X).all():
        raise SystemExit(f"{sp} {task} {split}: a feature is not finite")
    if task == "energy":
        g = np.load(v.RES / "classic" / sp / f"energy_evis_{split}.npz")
        if not np.array_equal(g["event_number"], z["event_number"]):
            raise SystemExit(f"{sp} {split}: the reference is not on the same showers")
        base = g["out"]                                                                # ln g(E_vis)
        target, truth = z["out"] - base, np.log(z["truth"]) - base
    else:
        base = theta_geo
        target, truth = (z["out"] - theta_geo) * 1e3, (z["truth"] - theta_geo) * 1e3
    return dict(X=X, target=target, truth=truth, base=base, z={"truth": z["truth"], "out": z["out"]})


def accuracy(task, base, delta, z):
    """sigma68 against the truth of the reference corrected by delta (delta = 0: the reference alone)."""
    if task == "energy":
        return sigma68(np.exp(base + delta) / z["truth"] - 1)
    return sigma68((base + delta / 1e3 - z["truth"]) * 1e3)


def fit(sp, task, ro, a, t0):
    from pysr import PySRRegressor

    val, test = load_split(sp, task, ro, "val"), load_split(sp, task, ro, "test")
    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(len(val["X"]))
    fit_i, sel_i = perm[:a.samples], perm[a.samples:a.samples + 50000]
    scale = np.maximum(np.abs(val["X"][fit_i]).std(axis=0), 1e-12)
    y_scale = float(np.std(val["target"][fit_i]))            # the search sees a target of unit spread (PySR tuning guide)
    names = FEATURES[task]
    model = PySRRegressor(
        niterations=a.niterations, populations=a.populations, maxsize=a.maxsize, parsimony=a.parsimony,
        warmup_maxsize_by=0.5,
        binary_operators=["+", "-", "*", "/"], unary_operators=["sqrt", "square", "log", "exp"],
        nested_constraints={"exp": {"exp": 0}, "square": {"square": 0}, "log": {"log": 0}},
        elementwise_loss="L1DistLoss()" if a.loss == "L1" else "L2DistLoss()",
        model_selection="best", progress=False, verbosity=0, random_state=a.seed, deterministic=True,
        parallelism="serial", temp_equation_file=True, delete_tempfiles=True)
    model.fit(val["X"][fit_i] / scale, val["target"][fit_i] / y_scale, variable_names=names)
    eq = model.equations_.reset_index(drop=True)
    # the choice, on other val showers: the simplest formula within the tolerance of the best mean absolute deviation
    mad = np.array([np.mean(np.abs(y_scale * model.predict(val["X"][sel_i] / scale, index=i) - val["target"][sel_i])) for i in range(len(eq))])
    ok = np.flatnonzero(mad <= mad.min() * (1 + a.tolerance))
    best = int(ok[np.argmin(eq.complexity.to_numpy()[ok])])
    # the same numbers on the selection showers (val): the configurations are compared on these, never on the test
    ps = y_scale * model.predict(val["X"][sel_i] / scale, index=best)
    zs = {k: val["z"][k][sel_i] for k in ("truth", "out")}
    acc_sel = dict(reference=accuracy(task, val["base"][sel_i], 0.0, zs), formula=accuracy(task, val["base"][sel_i], ps, zs),
                   network=accuracy(task, val["base"][sel_i], val["target"][sel_i], zs))
    acc_sel["kept_share_of_gain"] = (acc_sel["reference"] - acc_sel["formula"]) / (acc_sel["reference"] - acc_sel["network"])
    acc_sel["r2"] = float(1 - np.mean((ps - val["target"][sel_i]) ** 2) / np.var(val["target"][sel_i]))
    pred = y_scale * model.predict(test["X"] / scale, index=best)
    expr = f"{y_scale:.10g}*({model.sympy(best)})"
    tt = test["target"]
    # the printed formula (physical units) evaluated from its text must give the same predictions as the fitted model:
    # the fewest significant digits with a largest deviation of at most 1e-4 of the target's spread
    import sympy
    syms = {nm: sympy.Symbol(nm) for nm in names}
    for digits in (4, 5, 6, 8, 10, 12):
        phys = physical_equation(expr, dict(zip(names, scale.tolist())), digits=digits, tidy=True)
        f_txt = sympy.lambdify([syms[nm] for nm in names], sympy.sympify(phys, locals=syms), "numpy")
        printed = np.asarray(f_txt(*[test["X"][:, i] for i in range(len(names))]), np.float64) * np.ones(len(tt))
        printed_dev = float(np.max(np.abs(printed - pred)) / max(np.std(tt), 1e-12))
        if printed_dev <= 1e-4:
            break
    if printed_dev > 1e-4:
        raise SystemExit(f"{sp} {task}: the printed formula differs from the fitted model by {printed_dev:.2e} (in target std)")
    pred = printed                                  # every test number below is that of the printed formula
    r2 = 1 - np.mean((pred - tt) ** 2) / np.var(tt)
    acc = dict(reference=accuracy(task, test["base"], 0.0, test["z"]), formula=accuracy(task, test["base"], pred, test["z"]),
               network=accuracy(task, test["base"], tt, test["z"]))
    acc["kept_share_of_gain"] = (acc["reference"] - acc["formula"]) / (acc["reference"] - acc["network"])
    front = [dict(complexity=int(c), mad_selection=float(m), equation=str(e)) for c, m, e in zip(eq.complexity, mad, eq.equation)]
    out = dict(species=sp, task=task, readout=ro, target="ln p̂ − ln g(E_vis)" if task == "energy" else "θ̂ − θ_geo (mrad)",
               features=names, feature_scale=dict(zip(names, scale.tolist())), settings=dict(vars(a)), n_fit=len(fit_i),
               n_selection=len(sel_i), n_test=len(tt), chosen_complexity=int(eq.complexity[best]), equation=expr, equation_physical=phys,
               fidelity=dict(r2=float(r2), mae=float(np.mean(np.abs(pred - tt))), target_std=float(np.std(tt))),
               accuracy_vs_truth=acc, selection_val=acc_sel, printed_formula_digits=digits,
               printed_formula_max_dev_in_target_std=printed_dev, pareto_front=front)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{sp}_{task}_{ro}{a.tag}.json").write_text(json.dumps(out, indent=1, default=float))
    unit = "" if task == "energy" else " mrad"
    print(f"[{time.time() - t0:6.0f} s] {sp} {task} {ro}{a.tag}: complexity {out['chosen_complexity']}: {phys}\n"
          f"    fidelity R² {r2:.3f}, MAE {out['fidelity']['mae']:.4g}{unit} (target std {np.std(tt):.4g}); sigma68 reference "
          f"{acc['reference']:.4g}, formula {acc['formula']:.4g}, network {acc['network']:.4g}; kept {100 * acc['kept_share_of_gain']:.0f} % "
          f"of the network's gain (val selection: kept {100 * acc_sel['kept_share_of_gain']:.0f} %, R² {acc_sel['r2']:.3f})", flush=True)
    return out


def split_val(val, a):
    """Disjoint val subsets: fit and selection (the test showers are only for the final numbers)."""
    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(len(val["X"]))
    return perm[:a.fit_large], perm[a.fit_large:a.fit_large + 50000]


def metrics(task, part, idx, pred):
    """R² against the network's correction and the share of the network's sigma68 gain kept, on showers idx of part."""
    tgt = part["target"][idx]
    z = {"truth": part["z"]["truth"][idx]}
    ref = accuracy(task, part["base"][idx], 0.0, z)
    net = accuracy(task, part["base"][idx], tgt, z)
    got = accuracy(task, part["base"][idx], pred, z)
    return dict(r2=float(1 - np.mean((pred - tgt) ** 2) / np.var(tgt)), mae=float(np.mean(np.abs(pred - tgt))),
                s68_reference=ref, s68_model=got, s68_network=net, kept=float((ref - got) / (ref - net)))


def baselines(sp, task, ro, a, t0):
    """Linear, additive (one spline per feature, no interactions) and boosted-tree fits of the network's correction on the
    same features: how much of it the features explain at all, and how much of that is additive."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import SplineTransformer, StandardScaler

    val, test = load_split(sp, task, ro, "val"), load_split(sp, task, ro, "test")
    fit_i, sel_i = split_val(val, a)
    models = {"linear": make_pipeline(StandardScaler(), LinearRegression()),
              "additive": make_pipeline(SplineTransformer(n_knots=12, degree=3, knots="quantile", extrapolation="linear"),
                                        Ridge(alpha=1e-3)),
              "boosted": HistGradientBoostingRegressor(max_iter=500, random_state=a.seed)}
    out = {}
    for name, m in models.items():
        m.fit(val["X"][fit_i], val["target"][fit_i])
        out[name] = dict(selection=metrics(task, val, sel_i, m.predict(val["X"][sel_i])),
                         test=metrics(task, test, np.arange(len(test["X"])), m.predict(test["X"])))
        r = out[name]
        print(f"[{time.time() - t0:6.0f} s] {sp} {task} {ro} {name:8s}: selection R² {r['selection']['r2']:.3f}, kept "
              f"{100 * r['selection']['kept']:.0f} %; test R² {r['test']['r2']:.3f}, kept {100 * r['test']['kept']:.0f} %", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    fs_tag = "" if FEATURE_SET == "base" else f"_{FEATURE_SET}"
    (OUT / f"{sp}_{task}_{ro}_baselines{fs_tag}.json").write_text(json.dumps(dict(species=sp, task=task, readout=ro, features=FEATURES[task],
                                                                           n_fit=len(fit_i), n_selection=len(sel_i), models=out), indent=1))
    return out


def additive_sr(sp, task, ro, a, t0):
    """Two steps: an additive spline model of the network's correction (one smooth function per feature, no
    interactions), then a short PySR formula for each of its functions that carries at least a.min_share of the
    variance; the formula is the sum of these terms."""
    import sympy
    from pysr import PySRRegressor
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import SplineTransformer

    val, test = load_split(sp, task, ro, "val"), load_split(sp, task, ro, "test")
    fit_i, sel_i = split_val(val, a)
    names = FEATURES[task]
    X = val["X"][fit_i]
    st = SplineTransformer(n_knots=12, degree=3, knots="quantile", extrapolation="linear").fit(X)
    B = st.transform(X)
    ridge = Ridge(alpha=1e-3).fit(B, val["target"][fit_i])
    nb = B.shape[1] // len(names)

    def component(i, x):
        Xi = np.tile(X[:1], (len(x), 1))
        Xi[:, i] = x
        Bi = st.transform(Xi)[:, i * nb:(i + 1) * nb]
        return Bi @ ridge.coef_[i * nb:(i + 1) * nb]
    comps = [component(i, X[:, i]) for i in range(len(names))]
    means = [c.mean() for c in comps]
    share = np.array([np.var(c) for c in comps]) / np.var(val["target"][fit_i])
    keep = [i for i in range(len(names)) if share[i] >= a.min_share]
    rng = np.random.default_rng(a.seed + 1)
    terms, exprs = {}, []
    for i in keep:
        xs = X[rng.choice(len(X), 4000, replace=False), i]
        ys = component(i, xs) - means[i]
        sc = max(float(np.std(xs)), 1e-12)
        m = PySRRegressor(niterations=a.niterations, populations=a.populations, maxsize=a.term_maxsize, parsimony=0.001,
                          binary_operators=["+", "-", "*", "/"], unary_operators=["sqrt", "square", "log", "exp"],
                          nested_constraints={"exp": {"exp": 0}, "square": {"square": 0}, "log": {"log": 0}},
                          model_selection="best", progress=False, verbosity=0, random_state=a.seed, deterministic=True,
                          parallelism="serial", temp_equation_file=True, delete_tempfiles=True)
        m.fit((xs / sc)[:, None], ys, variable_names=[names[i]])
        xh = X[rng.choice(len(X), 4000, replace=False), i]
        yh = component(i, xh) - means[i]
        eq = m.equations_.reset_index(drop=True)
        mad = np.array([np.mean(np.abs(m.predict((xh / sc)[:, None], index=j) - yh)) for j in range(len(eq))])
        ok = np.flatnonzero(mad <= mad.min() * (1 + a.tolerance) + 1e-12)
        j = int(ok[np.argmin(eq.complexity.to_numpy()[ok])])
        terms[i] = (m, j, sc)
        exprs.append(physical_equation(str(m.sympy(j)), {names[i]: sc}))
        print(f"[{time.time() - t0:6.0f} s] {sp} {task} {ro}: term {names[i]} (variance share {share[i]:.3f}): {exprs[-1]}", flush=True)
    const = float(ridge.intercept_ + sum(means))

    def predict(Xq):
        y = np.full(len(Xq), const)
        for i, (m, j, sc) in terms.items():
            y += m.predict((Xq[:, i] / sc)[:, None], index=j)
        return y
    formula = str(sympy.N(sympy.sympify(f"{const} + " + " + ".join(f"({e})" for e in exprs)), 4)) if exprs else f"{const:.4g}"
    gam_sel = metrics(task, val, sel_i, ridge.predict(st.transform(val["X"][sel_i])))
    res = dict(species=sp, task=task, readout=ro, features=names, variance_share=dict(zip(names, share.tolist())),
               terms={names[i]: e for i, e in zip(keep, exprs)}, constant=const, formula=formula, settings=dict(vars(a)),
               additive_spline_selection=gam_sel, selection=metrics(task, val, sel_i, predict(val["X"][sel_i])),
               test=metrics(task, test, np.arange(len(test["X"])), predict(test["X"])))
    (OUT / f"{sp}_{task}_{ro}_additive{a.tag}.json").write_text(json.dumps(res, indent=1, default=float))
    print(f"[{time.time() - t0:6.0f} s] {sp} {task} {ro} additive formula: {formula}\n    selection R² {res['selection']['r2']:.3f} "
          f"(spline model {gam_sel['r2']:.3f}), kept {100 * res['selection']['kept']:.0f} %; test R² {res['test']['r2']:.3f}, kept "
          f"{100 * res['test']['kept']:.0f} %", flush=True)
    return res


def sparse_library(sp, task, ro, a, t0):
    """Sparse regression on a library of candidate terms (as SINDy, Brunton et al. 2016): every feature, its square and
    every product of two features, on standardized features. For each number of terms k the terms come from the lasso
    path and are refitted by least squares; the smallest k whose mean absolute deviation from the network on the
    selection showers is within a.tolerance of the best is chosen. Stability: the same choice on a.boot bootstrap
    resamples of the fit showers, and how often each chosen term recurs."""
    import itertools

    import sympy
    from sklearn.linear_model import lasso_path

    val, test = load_split(sp, task, ro, "val"), load_split(sp, task, ro, "test")
    fit_i, sel_i = split_val(val, a)
    names = FEATURES[task]
    mu, sd = val["X"][fit_i].mean(0), val["X"][fit_i].std(0)
    pairs = list(itertools.combinations(range(len(names)), 2))
    labels = names + [f"{n}^2" for n in names] + [f"{names[i]}*{names[j]}" for i, j in pairs]

    def lib(X):
        Z = (X - mu) / sd
        return np.hstack([Z, Z ** 2, np.stack([Z[:, i] * Z[:, j] for i, j in pairs], 1)])
    L_fit, L_sel, L_test = lib(val["X"][fit_i]), lib(val["X"][sel_i]), lib(test["X"])
    lm, ls = L_fit.mean(0), L_fit.std(0)

    def choose(rows):
        y = val["target"][fit_i][rows]
        Lf = (L_fit[rows] - lm) / ls
        _, coefs, _ = lasso_path(Lf, y - y.mean(), n_alphas=200)
        seen, cands = set(), []
        for c in coefs.T:                                   # terms in the order the path admits them
            act = tuple(np.flatnonzero(c != 0))
            if act and act not in seen and len(act) <= a.max_terms:
                seen.add(act)
                cands.append(act)
        evaluated = []
        for act in cands:
            A = np.column_stack([np.ones(len(rows)), L_fit[rows][:, act]])
            if a.robust:
                from sklearn.linear_model import HuberRegressor
                h = HuberRegressor(epsilon=1.35, alpha=0.0, max_iter=500).fit(L_fit[rows][:, act], y)
                beta = np.concatenate([[h.intercept_], h.coef_])
            else:
                beta = np.linalg.lstsq(A, y, rcond=None)[0]
            mad = np.mean(np.abs(beta[0] + L_sel[:, act] @ beta[1:] - val["target"][sel_i]))
            evaluated.append((act, beta, mad))
        top = min(c[2] for c in evaluated)
        ok = [c for c in evaluated if c[2] <= top * (1 + a.tolerance)]
        return min(ok, key=lambda c: (len(c[0]), c[2]))
    act, beta, mad = choose(np.arange(len(fit_i)))
    rng = np.random.default_rng(a.seed + 3)
    boots = [choose(rng.integers(0, len(fit_i), len(fit_i))) for _ in range(a.boot)]
    freq = {labels[t]: float(np.mean([t in b[0] for b in boots])) for t in act}
    same = float(np.mean([set(b[0]) == set(act) for b in boots]))
    # the formula in physical units
    sym = {n: sympy.Symbol(n) for n in names}
    zs = [(sym[n] - float(mu[i])) / float(sd[i]) for i, n in enumerate(names)]
    term_expr = zs + [z ** 2 for z in zs] + [zs[i] * zs[j] for i, j in pairs]
    expr = sympy.expand(float(beta[0]) + sum(float(b) * term_expr[t] for b, t in zip(beta[1:], act)))
    formula = str(sympy.N(expr, 4))
    pred_sel = beta[0] + L_sel[:, act] @ beta[1:]
    pred_test = beta[0] + L_test[:, act] @ beta[1:]
    res = dict(species=sp, task=task, readout=ro, features=names, terms=[labels[t] for t in act], n_terms=len(act),
               formula=formula, bootstrap=dict(resamples=a.boot, same_terms=same, term_frequency=freq,
                                                kept_selection=[float(metrics(task, val, sel_i, b[1][0] + L_sel[:, b[0]] @ b[1][1:])["kept"])
                                                                for b in boots[:5]]),
               selection=metrics(task, val, sel_i, pred_sel), test=metrics(task, test, np.arange(len(test["X"])), pred_test),
               settings=dict(vars(a)))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{sp}_{task}_{ro}_sparse{a.tag}.json").write_text(json.dumps(res, indent=1, default=float))
    print(f"[{time.time() - t0:6.0f} s] {sp} {task} {ro} sparse: {len(act)} terms {res['terms']}\n    formula: {formula}\n"
          f"    selection R² {res['selection']['r2']:.3f}, kept {100 * res['selection']['kept']:.0f} %; test R² {res['test']['r2']:.3f}, "
          f"kept {100 * res['test']['kept']:.0f} %; bootstrap: same terms {100 * same:.0f} %, frequencies {freq}", flush=True)
    return res


VARIANTS = {"{t}_{ro}_iterA": "PySR, squared loss, at most 20 nodes", "{t}_{ro}_iterB": "PySR, absolute loss, at most 20 nodes",
            "{t}_{ro}": "PySR, absolute loss, at most 25 nodes, larger search (chosen: the reported search)",
            "{t}_{ro}_iterD": "PySR, absolute loss, at most 20 nodes, more features",
            "{t}_{ro}_sparse": "sparse library regression, squared loss",
            "{t}_{ro}_sparse_iterE": "sparse library regression, Huber loss",
            "{t}_{ro}_iterF": "PySR, absolute loss, at most 20 nodes, with the front-channel angle"}


def variants(a):
    """Every variant's printed formula on one common val subset that none of them was fitted on (showers 100,000-150,000
    of the seed-42 order), beside the baselines, which are scored on the same subset."""
    import sympy
    rows = []
    for task in ("energy", "angle"):
        for key, label in VARIANTS.items():
            f = OUT / f"proton_{key.format(t=task, ro=a.readout)}.json"
            if not f.exists():
                continue
            r = json.loads(f.read_text())
            eq = r.get("equation_physical", r.get("formula"))
            names = r["features"]
            fs = next(k for k, v_ in FEATURE_SETS.items() if v_[task] == names)
            global FEATURE_SET, FEATURES
            FEATURE_SET, FEATURES = fs, FEATURE_SETS[fs]
            val = load_split("proton", task, a.readout, "val")
            sel = np.random.default_rng(42).permutation(len(val["X"]))[100000:150000]
            syms = [sympy.Symbol(nm) for nm in names]
            fn = sympy.lambdify(syms, sympy.sympify(eq, locals=dict(zip(names, syms))), "numpy")
            pred = np.asarray(fn(*[val["X"][sel, i] for i in range(len(names))]), np.float64) * np.ones(len(sel))
            m = metrics(task, val, sel, pred)
            rows.append(dict(task=task, variant=label, size=r.get("chosen_complexity", r.get("n_terms")), r2=m["r2"], kept=m["kept"]))
        b = json.loads((OUT / f"proton_{task}_{a.readout}_baselines.json").read_text())["models"]
        for name in ("linear", "additive", "boosted"):
            rows.append(dict(task=task, variant=f"baseline: {name} (not a formula)" if name == "boosted" else f"baseline: {name}",
                             size=None, r2=b[name]["selection"]["r2"], kept=b[name]["selection"]["kept"]))
    d = pd.DataFrame(rows)
    d.to_csv(v.RES / f"symbolic_variants_{a.readout}.csv", index=False, float_format="%.6g")
    md = [f"\n**The variants of the {a.readout} distillation, protons, scored on 50,000 val showers that none of them was fitted on "
          "(the choice was made on val; the test showers were not used)**\n",
          "| task | variant | size | R² vs network | share of the network's gain kept |", "|---|---|---|---|---|"]
    for _, r in d.iterrows():
        md.append(f"| {r.task} | {r.variant} | {'–' if pd.isna(r['size']) else int(r['size'])} | {r.r2:.3f} | {100 * r.kept:.0f} % |")
    (v.RES / f"symbolic_variants_{a.readout}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def summary(a):
    """The table of the final formulas (tag ""), evaluated again from their printed text on the test showers: R² against the
    network on all showers and without the 1 % largest deviations, the share of the network's gain kept with a 95 %
    bootstrap interval (1000 resamples of the showers), the second seed and the boosted-tree bound of the same features."""
    import sympy
    rows = []
    for sp in v.PAIR_SET:
        for task in ("energy", "angle"):
            r = json.loads((OUT / f"{sp}_{task}_{a.readout}.json").read_text())
            bj = json.loads((OUT / f"{sp}_{task}_{a.readout}_baselines.json").read_text())
            b = bj["models"]
            r7 = json.loads((OUT / f"{sp}_{task}_{a.readout}_seed7.json").read_text())
            names = r["features"]
            if names != FEATURES[task] or r7["features"] != names or bj["features"] != names:
                raise SystemExit(f"{sp} {task}: the formulas and the baselines must use the base features")
            te = load_split(sp, task, a.readout, "test")
            syms = [sympy.Symbol(nm) for nm in names]
            fn = sympy.lambdify(syms, sympy.sympify(r["equation_physical"], locals=dict(zip(names, syms))), "numpy")
            pred = np.asarray(fn(*[te["X"][:, i] for i in range(len(names))]), np.float64) * np.ones(len(te["target"]))
            tgt = te["target"]
            m = metrics(task, te, np.arange(len(tgt)), pred)
            if abs(m["kept"] - r["accuracy_vs_truth"]["kept_share_of_gain"]) > 1e-9 or abs(m["r2"] - r["fidelity"]["r2"]) > 1e-9:
                raise SystemExit(f"{sp} {task}: the printed formula does not reproduce the stored test numbers")
            res = np.abs(pred - tgt)
            keep = np.argsort(res)[:len(res) - len(res) // 100]
            r2_trim = float(1 - np.mean((pred[keep] - tgt[keep]) ** 2) / np.var(tgt[keep]))
            if task == "energy":
                err = [np.exp(te["base"] + d) / te["z"]["truth"] - 1 for d in (0.0, pred, tgt)]
            else:
                err = [(te["base"] + d / 1e3 - te["z"]["truth"]) * 1e3 for d in (0.0, pred, tgt)]
            rng = np.random.default_rng(0)
            boot = []
            for _ in range(1000):
                j = rng.integers(0, len(tgt), len(tgt))
                s_ref, s_f, s_n = (sigma68(e_[j]) for e_ in err)
                boot.append((s_ref - s_f) / (s_ref - s_n))
            lo, hi = np.quantile(boot, [0.025, 0.975])
            rows.append(dict(species=sp, task=task, complexity=r["chosen_complexity"], formula=r["equation_physical"], r2=m["r2"],
                             r2_without_1pct=r2_trim, s68_reference=m["s68_reference"], s68_formula=m["s68_model"],
                             s68_network=m["s68_network"], kept=m["kept"], kept_lo=lo, kept_hi=hi,
                             kept_seed7=r7["accuracy_vs_truth"]["kept_share_of_gain"], complexity_seed7=r7["chosen_complexity"],
                             formula_seed7=r7["equation_physical"], kept_boosted=b["boosted"]["test"]["kept"],
                             share_sq_dev_in_1pct=float(np.sum(np.sort(res)[len(res) - len(res) // 100:] ** 2) / np.sum(res ** 2)),
                             max_abs_formula=float(np.abs(pred).max()), max_abs_network=float(np.abs(tgt).max()),
                             outside_network_range=float(np.mean((pred < tgt.min()) | (pred > tgt.max()))), n_test=len(tgt)))
            print(f"{sp} {task}: kept {100 * m['kept']:.1f} % [{100 * lo:.1f}, {100 * hi:.1f}], R² {m['r2']:.3f} / {r2_trim:.3f}", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(v.RES / f"symbolic_{a.readout}.csv", index=False, float_format="%.6g")
    T = {"en": dict(head=f"**What the {a.readout} networks add to a simple reference, as a formula (test showers)**",
                    cols=["species", "task", "size", "R² vs network: all / without the 1 % largest deviations",
                          "σ68: reference / formula / network", "share of the network's gain kept: formula [95 %] / second seed / boosted trees"],
                    task={"energy": "momentum", "angle": "polar angle (mrad)"}, flist="The formulas (size = number of nodes; the "
                    "features as listed above):", target={"energy": "ln p̂ − ln g(E_vis) =", "angle": "θ̂ − θ_geo (mrad) ="}),
         "hu": dict(head=f"**Amit a {a.readout} hálók egy egyszerű referenciához hozzáadnak, képletként (tesztzáporok)**",
                    cols=["részecske", "feladat", "méret", "R² a hálóhoz: összes / a legnagyobb eltérésű 1 % nélkül",
                          "σ68: referencia / képlet / háló", "a háló nyereségéből megtartott rész: képlet [95 %] / második seed / boosted fa"],
                    task={"energy": "impulzus", "angle": "polárszög (mrad)"}, flist="A képletek (méret = a csomópontok száma; a "
                    "jellemzők a fenti listában):", target={"energy": "ln p̂ − ln g(E_vis) =", "angle": "θ̂ − θ_geo (mrad) ="})}
    for lang, t in T.items():
        sp_name = {"en": {s_: s_ for s_ in v.PAIR_SET}, "hu": {"proton": "proton", "pion": "pion", "electron": "elektron"}}[lang]
        num = (lambda x, nd: f"{x:.{nd}f}".replace(".", ",").replace("-", "−")) if lang == "hu" else (lambda x, nd: f"{x:.{nd}f}".replace("-", "−"))
        md = [t["head"], "", "| " + " | ".join(t["cols"]) + " |", "|---|---|---|---|---|---|"]
        for _, r in d.iterrows():
            f = (lambda x: num(100 * x, 2) + " %") if r.task == "energy" else (lambda x: num(x, 3))
            md.append(f"| {sp_name[r.species]} | {t['task'][r.task]} | {r.complexity} | {num(r.r2, 2)} / {num(r.r2_without_1pct, 2)} | "
                      f"{f(r.s68_reference)} / {f(r.s68_formula)} / {f(r.s68_network)} | {num(100 * r.kept, 0)} % [{num(100 * r.kept_lo, 0)}"
                      f"{'; ' if lang == 'hu' else ', '}{num(100 * r.kept_hi, 0)}] / {num(100 * r.kept_seed7, 0)} % / {num(100 * r.kept_boosted, 0)} % |")
        md += ["", t["flist"], ""]
        for _, r in d.iterrows():
            md.append(f"- {sp_name[r.species]}, {t['task'][r.task].split(' (')[0]} (size {r.complexity}): "
                      f"{t['target'][r.task]} `{r.formula}`" if lang == "en" else
                      f"- {sp_name[r.species]}, {t['task'][r.task].split(' (')[0]} ({r.complexity} csomópont): "
                      f"{t['target'][r.task]} `{r.formula}`")
        (v.RES / f"symbolic_{a.readout}{'' if lang == 'en' else '_hu'}.md").write_text("\n".join(md) + "\n")
        print("\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--species", nargs="+", default=list(v.PAIR_SET))
    ap.add_argument("--tasks", nargs="+", default=["energy", "angle"])
    ap.add_argument("--readout", default="hw1")
    ap.add_argument("--loss", choices=("L2", "L1"), default="L2")
    ap.add_argument("--maxsize", type=int, default=20)
    ap.add_argument("--niterations", type=int, default=100)
    ap.add_argument("--populations", type=int, default=20)
    ap.add_argument("--samples", type=int, default=10000)
    ap.add_argument("--tolerance", type=float, default=0.02, help="relative MAD tolerance of the choice on the Pareto front")
    ap.add_argument("--parsimony", type=float, default=0.001, help="PySR complexity penalty (the target has unit spread)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="")
    ap.add_argument("--mode", choices=("formula", "baselines", "additive", "sparse", "summary", "variants"), default="formula")
    ap.add_argument("--max-terms", type=int, default=8, help="sparse: largest number of library terms")
    ap.add_argument("--feature-set", choices=tuple(FEATURE_SETS), default="base")
    ap.add_argument("--robust", action="store_true", help="sparse: refit the chosen terms with a Huber loss")
    ap.add_argument("--boot", type=int, default=20, help="sparse: bootstrap resamples of the fit showers")
    ap.add_argument("--fit-large", type=int, default=100000, help="val showers for the baselines and the additive model")
    ap.add_argument("--min-share", type=float, default=0.01, help="additive: smallest variance share of a term")
    ap.add_argument("--term-maxsize", type=int, default=10, help="additive: largest complexity of one term")
    a = ap.parse_args()
    global FEATURE_SET, FEATURES
    FEATURE_SET, FEATURES = a.feature_set, FEATURE_SETS[a.feature_set]
    t0 = time.time()
    if a.mode in ("summary", "variants"):
        return {"summary": summary, "variants": variants}[a.mode](a)
    if a.mode != "formula":
        for sp in a.species:
            for task in a.tasks:
                {"baselines": baselines, "additive": additive_sr, "sparse": sparse_library}[a.mode](sp, task, a.readout, a, t0)
        return
    for sp in a.species:
        for task in a.tasks:
            fit(sp, task, a.readout, a, t0)


if __name__ == "__main__":
    main()
