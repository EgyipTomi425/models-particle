"""Predictions per second of the v3 models (forward pass only, as evaluated: bf16 autocast, the readout's tokens built
on the GPU from the cells, merged A+B cells for segmentation). Batches of 64 pairs or 512 showers from the test split,
20 warm-up batches, then 200 timed batches; one model at a time on the otherwise idle GPU (besides the foreign process).

    python lib/scripts/v3_speed.py
Output: lib/readout/results/v3/speed.json ({"species|task|readout": predictions per second})
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3_train as v  # noqa: E402


def main():
    out = {}
    f = v.RES / "speed.json"
    for sp in ("proton", "pion", "electron"):
        sh = v.Showers(sp)
        tab = pq.read_table(v.PAIRS / f"pairs_{v.PAIR_SET[sp]}" / "part-00000.parquet").to_pandas()
        pairs = np.stack([sh.index_of(tab.event_a.to_numpy()), sh.index_of(tab.event_b.to_numpy())], 1)
        pb, sb = v.PairBatches(sh, pairs), v.SingleBatches(sh)
        seg_ids = np.flatnonzero(tab.split.to_numpy() == "test")
        reg_ids = np.flatnonzero(sh.split == 2)
        for task in ("seg", "energy", "angle"):
            for ro, widths in v.READOUTS.items():
                ck = v.CK / sp / f"{task}_{ro}.pt"
                if not ck.exists():
                    continue
                cuts = np.concatenate([[0], np.cumsum(widths)])
                net = v.make_model(task, len(widths))
                net.load_state_dict(torch.load(ck, map_location="cuda"))
                net.eval()
                bs = 64 if task == "seg" else 512
                ids = seg_ids if task == "seg" else reg_ids
                n_done = 0
                with torch.no_grad():
                    for i in range(220):
                        sel = torch.as_tensor(ids[(i * bs) % (len(ids) - bs):][:bs], device="cuda")
                        if i == 20:
                            torch.cuda.synchronize()
                            t = time.time()
                        tb = pb.batch(sel, cuts, merge=True) if task == "seg" else sb.batch(sel, cuts)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            net(tb, pb.pos, pb.exists) if task == "seg" else net(tb, sb.pos)
                        if i >= 20:
                            n_done += len(sel)
                    torch.cuda.synchronize()
                out[f"{sp}|{task}|{ro}"] = n_done / (time.time() - t)
                print(f"{sp} {task} {ro}: {out[f'{sp}|{task}|{ro}']:,.0f} per s", flush=True)
                del net
        del sh, pb, sb
        torch.cuda.empty_cache()
    f.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
