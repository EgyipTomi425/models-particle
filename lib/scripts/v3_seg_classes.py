"""Segmentation by overlap class (test pairs): the class composition and how the 60-layer network behaves in each class.

Per species and overlap class: pairs; the share of pairs with both showers contained (the energy at least 5 towers from
the detector edge, lib/cache/v3/edge_<species>.npy of v3_reliability.py); MAE_w60 of the network; MAE_w60 of a
constant answer p = 0.5 in every cell (no information); their ratio; the network's energy-weighted decisiveness
<|2p - 1|>; the share of pairs whose slots came out swapped (A/B order is arbitrary, so about 50 %).

    python lib/scripts/v3_seg_classes.py [--split test]
Output: lib/readout/results/v3/seg_classes_<split>.md / .csv
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3_train as v  # noqa: E402


class Half(torch.nn.Module):
    """p = 0.5 in every cell (logit 0)."""

    def forward(self, tb, pos, ex):
        return torch.zeros(len(tb["E"]), device="cuda")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    rows, md = [], [f"\n**Segmentation by overlap class ({a.split} pairs, 60-layer network)**\n",
                    "| species | overlap class | pairs | both showers contained | MAE_w60 network | MAE_w60 of p = 0.5 | ratio "
                    "| decisiveness ⟨\\|2p − 1\\|⟩ | slots swapped |", "|---|---|---|---|---|---|---|---|---|"]
    for sp in ("proton", "pion", "electron"):
        sh = v.Showers(sp)
        tab = pq.read_table(v.PAIRS / f"pairs_{v.PAIR_SET[sp]}" / "part-00000.parquet").to_pandas()
        pairs = np.stack([sh.index_of(tab.event_a.to_numpy()), sh.index_of(tab.event_b.to_numpy())], 1)
        ids = np.flatnonzero(tab.split.to_numpy() == a.split)
        z = np.load(v.RES / sp / f"seg_60_{a.split}.npz")
        if not np.array_equal(z["pair"], tab.pair.to_numpy()[ids]):
            raise ValueError(f"{sp}: the results are not the {a.split} pairs in order")
        half = v.eval_seg(Half(), v.PairBatches(sh, pairs), torch.as_tensor(ids, device="cuda"), np.arange(61), batch=256)["mae_layer"]
        edge = np.load(v.CK / f"edge_{sp}.npy")
        contained = (edge[pairs[ids, 0]] >= 5) & (edge[pairs[ids, 1]] >= 5)
        cls = tab.overlap.to_numpy()[ids]
        for c in (0, 10, 20, 30, 40):
            m = cls == c
            r = dict(species=sp, overlap=c, pairs=int(m.sum()), contained=contained[m].mean(), mae=z["mae_layer"][m].mean(),
                     mae_half=half[m].mean(), decisiveness=z["decisiveness"][m].mean(), swapped=z["swapped"][m].mean())
            rows.append(r)
            md.append(f"| {sp} | {'40+' if c == 40 else c} % | {r['pairs']:,} | {100 * r['contained']:.1f} % | {r['mae']:.4f} | "
                      f"{r['mae_half']:.4f} | {r['mae'] / r['mae_half']:.3f} | {r['decisiveness']:.3f} | {100 * r['swapped']:.1f} % |")
        del sh
        torch.cuda.empty_cache()
    (v.RES / f"seg_classes_{a.split}.md").write_text("\n".join(md) + "\n")
    pd.DataFrame(rows).to_csv(v.RES / f"seg_classes_{a.split}.csv", index=False, float_format="%.6g")
    print("\n".join(md))


if __name__ == "__main__":
    main()
