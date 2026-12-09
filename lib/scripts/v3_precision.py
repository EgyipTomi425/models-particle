"""bf16 against fp32 inference of the v3 momentum and angle networks on the test showers.

The networks were trained with bf16 autocast; the final scoring (v3_train.py --eval-only) runs in fp32 with deterministic
GPU algorithms. Per species, task and readout, on the same test showers: sigma68 of the error with bf16 and with fp32
inference, the loss against the 60 layers with each, and the per-shower difference of the two predictions (sigma68 and
RMS; momentum as a fraction of p, angle in mrad). Only the test showers are loaded on the GPU.

    python lib/scripts/v3_precision.py [--species proton pion electron]
Output: lib/readout/results/v3/precision_test.md and precision_test.csv

--determinism: is the final scoring reproducible? For one species and readout (all test pairs and showers, the full
shower store as in v3_train.py): two fp32 runs with deterministic GPU algorithms of the segmentation and momentum
networks against the stored final-scoring results, bit for bit, and two bf16 runs with the default algorithms against
each other. Output: determinism_test.md.
    python lib/scripts/v3_precision.py --determinism --species proton --readout hw1
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import v3_train as v  # noqa: E402

RO = ("60", "hw1", "epic7", "f7")


def sigma68(x):
    q16, q84 = np.quantile(x, [0.16, 0.84])
    return (q84 - q16) / 2


class TestShowers(v.Showers):
    """The test showers of a species on the GPU, in the order of v3_train.Showers (ascending event number)."""

    def __init__(self, species):
        d = v.DATA / species
        self.dev = torch.device("cuda")
        split = np.load(d / "split.npy")
        keep = np.flatnonzero(split == v.SPLITS["test"])
        ptr = np.load(d / "ptr.npy")
        cnt = ptr[keep + 1] - ptr[keep]
        rows = np.repeat(ptr[keep] - np.concatenate([[0], np.cumsum(cnt)[:-1]]), cnt) + np.arange(int(cnt.sum()))
        self.ptr = torch.as_tensor(np.concatenate([[0], np.cumsum(cnt)]), device=self.dev)
        for n in ("ix", "iy", "k", "e"):
            setattr(self, n, torch.as_tensor(np.load(d / f"{n}.npy", mmap_mode="r")[rows], device=self.dev))
        self.pos = torch.as_tensor(np.load(d / "pos.npy") / 1000.0, device=self.dev).float()
        self.exists = torch.as_tensor(np.load(d / "exists.npy"), device=self.dev)
        self.event = np.load(d / "event_number.npy")[keep]
        self.split = split[keep]
        self.momentum, self.theta = np.load(d / "momentum.npy")[keep], np.load(d / "theta.npy")[keep]


def load_net(sp, task, ro):
    net = v.make_model(task, len(v.READOUTS[ro]))
    net.load_state_dict(torch.load(v.CK / sp / f"{task}_{ro}.pt", map_location="cuda"))
    return net.eval()


@torch.no_grad()
def determinism(sp, ro):
    import warnings

    import pyarrow.parquet as pq
    cuts = np.concatenate([[0], np.cumsum(v.READOUTS[ro])])
    sh = v.Showers(sp)
    tab = pq.read_table(v.PAIRS / f"pairs_{v.PAIR_SET[sp]}" / "part-00000.parquet").to_pandas()
    pairs = np.stack([sh.index_of(tab.event_a.to_numpy()), sh.index_of(tab.event_b.to_numpy())], 1)
    pb = v.PairBatches(sh, pairs)
    test = np.flatnonzero(tab.split.to_numpy() == "test")
    stored = np.load(v.RES / sp / f"seg_{ro}_test.npz")
    if not np.array_equal(stored["pair"], tab.pair.to_numpy()[test]):
        raise SystemExit("the stored pairs are not the test pairs in table order")
    ids = torch.as_tensor(test, device="cuda")
    net = load_net(sp, "seg", ro)
    torch.use_deterministic_algorithms(True, warn_only=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        runs = [v.eval_seg(net, pb, ids, cuts, amp=False) for _ in range(2)]
        reg = load_net(sp, "energy", ro)
        tid = torch.as_tensor(np.flatnonzero(sh.split == v.SPLITS["test"]), device="cuda")
        outs = [v.predict_reg(reg, v.SingleBatches(sh), tid, cuts, amp=False) for _ in range(2)]
    nondet = sorted({str(w.message)[:120] for w in caught if "determinis" in str(w.message)})
    fields = [k for k in runs[0] if k in stored.files]
    seg_same = [all(np.array_equal(r[k], stored[k]) for k in fields) for r in runs]
    z = np.load(v.RES / sp / f"energy_{ro}_test.npz")
    reg_same = [bool(np.array_equal(o, z["out"])) for o in outs]
    torch.use_deterministic_algorithms(False)
    b16 = [v.eval_seg(net, pb, ids, cuts, amp=True)["mae_layer"] for _ in range(2)]
    d = np.abs(b16[0] - b16[1])
    yes = lambda ok: "yes" if ok else "NO"  # noqa: E731
    md = [f"**Reproducibility of the final scoring: {sp}, {ro}, test split ({len(test):,} pairs, {len(tid):,} showers)**", "",
          "| check | result |", "|---|---|",
          f"| segmentation: two fp32 runs with deterministic GPU algorithms against the stored results, bit for bit "
          f"({', '.join(fields)}) | {yes(seg_same[0])} / {yes(seg_same[1])} |",
          f"| momentum: two fp32 runs with deterministic GPU algorithms against the stored outputs, bit for bit | "
          f"{yes(reg_same[0])} / {yes(reg_same[1])} |",
          f"| warnings about operations without a deterministic implementation | {'; '.join(nondet) if nondet else 'none'} |",
          f"| segmentation: two bf16 runs with the default GPU algorithms, pairs whose MAE_w60 differs by more than 1e-4 | "
          f"{int((d > 1e-4).sum()):,} of {len(d):,} ({100 * np.mean(d > 1e-4):.1f} %); largest difference {d.max():.3f} |",
          f"| the same two bf16 runs: mean MAE_w60 | {b16[0].mean():.6f} / {b16[1].mean():.6f} (fp32: {stored['mae_layer'].mean():.6f}) |"]
    (v.RES / "determinism_test.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    if not (all(seg_same) and all(reg_same)):
        raise SystemExit("the final scoring is not reproduced bit for bit")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--species", nargs="+", default=list(v.PAIR_SET))
    ap.add_argument("--determinism", action="store_true", help="the reproducibility check of the final scoring (see above)")
    ap.add_argument("--readout", default="hw1", help="--determinism: the readout")
    a = ap.parse_args()
    if a.determinism:
        return determinism(a.species[0], a.readout)
    torch.use_deterministic_algorithms(True, warn_only=True)
    rows = []
    for sp in a.species:
        sh = TestShowers(sp)
        sb = v.SingleBatches(sh)
        ids = torch.arange(len(sh.event), device="cuda")
        for task in ("energy", "angle"):
            base = {}
            for ro in RO:
                cuts = np.concatenate([[0], np.cumsum(v.READOUTS[ro])])
                net = v.make_model(task, len(v.READOUTS[ro]))
                net.load_state_dict(torch.load(v.CK / sp / f"{task}_{ro}.pt", map_location="cuda"))
                net.eval()
                ob = v.predict_reg(net, sb, ids, cuts, amp=True)
                of = v.predict_reg(net, sb, ids, cuts, amp=False)
                official = np.load(v.RES / sp / f"{task}_{ro}_test.npz")
                if not np.array_equal(official["event_number"], sh.event) or np.abs(official["out"] - of).max() > 1e-5:
                    raise SystemExit(f"{sp} {task} {ro}: the fp32 outputs are not the final scoring's")
                truth = sh.momentum if task == "energy" else sh.theta
                if task == "energy":
                    eb, ef, diff = np.exp(ob) / truth - 1, np.exp(of) / truth - 1, (np.exp(ob) - np.exp(of)) / truth
                else:
                    eb, ef, diff = (ob - truth) * 1e3, (of - truth) * 1e3, (ob - of) * 1e3
                sb16, sf32 = sigma68(eb), sigma68(ef)
                if ro == "60":
                    base = dict(bf16=sb16, fp32=sf32)
                hi = sh.momentum >= 5
                rows.append(dict(species=sp, task=task, readout=ro, sigma68_bf16=sb16, sigma68_fp32=sf32,
                                 change=sb16 / sf32 - 1, loss_bf16=sb16 / base["bf16"] - 1, loss_fp32=sf32 / base["fp32"] - 1,
                                 diff_sigma68=sigma68(diff), diff_rms=float(np.sqrt(np.mean(diff ** 2))),
                                 diff_rms_above5=float(np.sqrt(np.mean(diff[hi] ** 2))), n=len(diff)))
                r = rows[-1]
                print(f"{sp} {task} {ro}: sigma68 bf16 {sb16:.5g} fp32 {sf32:.5g} ({100 * r['change']:+.2f} %); per shower "
                      f"sigma68 {r['diff_sigma68']:.4g}, rms {r['diff_rms']:.4g}", flush=True)
                del net
        del sh, sb
        torch.cuda.empty_cache()
    d = pd.DataFrame(rows)
    d.to_csv(v.RES / "precision_test.csv", index=False, float_format="%.6g")
    md = ["\n**bf16 against fp32 inference of the momentum and angle networks (test showers; the final scoring is fp32)**\n",
          "The per-shower difference of the two predictions: σ68 over all showers, RMS over the showers above 5 GeV/c. Below "
          "2 GeV/c a few showers differ by much more (the RMS over all showers is in precision_test.csv).\n",
          "| species | task | readout | σ68 bf16 | σ68 fp32 | bf16 / fp32 − 1 | loss vs 60, bf16 | loss vs 60, fp32 | "
          "bf16 − fp32 per shower: σ68 | RMS above 5 GeV/c |", "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in d.iterrows():
        f = (lambda x: f"{100 * x:.2f} %") if r.task == "energy" else (lambda x: f"{x:.3f} mrad")
        loss = (lambda x: "–") if r.readout == "60" else (lambda x: f"{100 * x:+.1f} %")
        md.append(f"| {r.species} | {'momentum' if r.task == 'energy' else 'polar angle'} | {r.readout} | {f(r.sigma68_bf16)} | "
                  f"{f(r.sigma68_fp32)} | {100 * r.change:+.2f} % | {loss(r.loss_bf16)} | {loss(r.loss_fp32)} | "
                  f"{f(r.diff_sigma68)} | {f(r.diff_rms_above5)} |")
    (v.RES / "precision_test.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
