"""Ahead-of-time compiled v3 momentum / angle networks for C++ (AOTInductor), and a test batch to check the C++ side.

torch.export captures the network (with the inference fast paths of readout/net3.py) into one graph with a variable
number of showers and cells; AOTInductor compiles it into a .pt2 package (fused Triton GPU kernels, no Python needed),
which C++ loads with libtorch's torch::inductor::AOTIModelPackageLoader (lib/cpp/v3_infer). The package takes the cells
of a batch of showers, as the GPU store holds them, and does the token building of readout/train.tokens itself:
    shower index b (int64, sorted), tower ix, iy (int64), layer k (int64), energy e (float64, GeV), lattice positions
    pos (2, L, L, float32, m), and an int64 tensor of length B (only its length is used: the number of showers).
Output: the network output per shower (ln p for momentum, theta in rad for angle), float32. The package runs in
fp32 (TF32 matrix products), see --bf16.

Also writes a test batch (the first --test-showers showers of a fixed random sample of the test split) as raw little-endian files
with the Python outputs of the same package, so the C++ program can check that it gets the same numbers.

    python lib/scripts/v3_export_aoti.py --species pion --task energy --readout 60
Output: lib/cache/v3/aoti/<species>_<task>_<readout>.pt2 and lib/cache/v3/aoti/test_<species>_<readout>/
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch._inductor.codecache  # noqa: F401  (aoti_load_package needs it loaded)
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3_train as v  # noqa: E402
from lib.readout import train as tr  # noqa: E402

OUT = v.CK / "aoti"


def tokens(b, ix, iy, k, e, B, cuts):
    """readout/train.tokens for one shower per event (E_B = 0), with the fields the networks use. torch.unique is asked
    for its counts as well: without them it returns an undefined tensor, which the AOTInductor runtime rejects."""
    dev = b.device
    cuts = np.asarray(cuts)
    C = len(cuts) - 1
    L, NL = tr.LATTICE, tr.N_LAYERS
    lut = torch.as_tensor(np.repeat(np.arange(C), np.diff(cuts)), device=dev)
    z_c = torch.as_tensor((cuts[:-1] + cuts[1:]) / 2.0 / NL, device=dev, dtype=torch.float32)
    w_c = torch.as_tensor(np.diff(cuts).astype(np.float32), device=dev)
    key = ((b * L + ix) * L + iy) * C + lut[k]
    ukey, inv, _ = torch.unique(key, sorted=True, return_inverse=True, return_counts=True)
    E = torch.zeros(ukey.shape[0], dtype=torch.float64, device=dev).index_add_(0, inv, e)
    t_c = ukey % C
    ut, tower, _ = torch.unique(ukey // C, sorted=True, return_inverse=True, return_counts=True)
    return dict(B=B, C=C, n_towers=ut.shape[0], tower=tower, tower_b=ut // (L * L), tower_ix=(ut // L) % L,
                tower_iy=ut % L, E=(E * 1e3).float(), dens=(E * 1e3 / w_c[t_c]).float(), z=z_c[t_c], w=w_c[t_c] / NL,
                tok_b=(ut // (L * L))[tower], tok_c=t_c, geo_c=torch.stack([z_c, w_c / NL], 1))


class FromCells(nn.Module):
    """readout/train.tokens followed by the network, as one module with tensor inputs only."""

    def __init__(self, net, cuts, amp):
        super().__init__()
        self.net = net
        self.cuts = cuts
        self.amp = amp

    def forward(self, b, ix, iy, k, e, pos, nshowers):
        tb = tokens(b, ix, iy, k, e, nshowers.shape[0], self.cuts)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            return self.net(tb, pos).float()


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--species", default="pion")
    ap.add_argument("--task", default="energy", choices=("energy", "angle"))
    ap.add_argument("--readout", default="60")
    ap.add_argument("--max-autotune", action="store_true")
    ap.add_argument("--test-showers", type=int, default=4096)
    ap.add_argument("--reuse", action="store_true", help="keep an existing package, only write the test batch")
    ap.add_argument("--bf16", action="store_true", help="bf16 autocast inside the package (with torch 2.10 the package "
                    "compiles but its run fails in the AOTInductor runtime: aoti_torch_get_data_ptr; fp32 works)")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True          # fp32 matrix products on the tensor cores (TF32)
    sh = v.Showers(a.species)
    cuts = np.concatenate([[0], np.cumsum(v.READOUTS[a.readout])])
    net = v.make_model(a.task, len(v.READOUTS[a.readout]))
    net.load_state_dict(torch.load(v.CK / a.species / f"{a.task}_{a.readout}.pt", map_location="cuda"))
    net.eval()
    model = FromCells(net, cuts, a.bf16).eval()
    sample = np.random.default_rng(0).permutation(np.flatnonzero(sh.split == 2))[:a.test_showers]

    def inputs(ids):
        b, ix, iy, k, e = sh.rows(torch.as_tensor(ids, device="cuda"))
        return (b, ix, iy, k, e, sh.pos, torch.zeros(len(ids), dtype=torch.int64, device="cuda"))

    pkg = OUT / f"{a.species}_{a.task}_{a.readout}{'_bf16' if a.bf16 else ''}.pt2"
    if not (a.reuse and pkg.exists()):
        compile_package(model, inputs(sample[:512]), pkg, a.max_autotune)
    write_test_batch(a, sh, model, pkg, sample, inputs)


def compile_package(model, ex, pkg, max_autotune):
    rows, showers = torch.export.Dim("rows", min=2), torch.export.Dim("showers", min=2)
    dyn = ({0: rows}, {0: rows}, {0: rows}, {0: rows}, {0: rows}, None, {0: showers})
    t0 = time.time()
    with torch.no_grad():
        ep = torch.export.export(model, ex, dynamic_shapes=dyn)
    print(f"exported in {time.time() - t0:.0f} s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    opts = {"max_autotune": True} if max_autotune else {}
    t0 = time.time()
    torch._inductor.aoti_compile_and_package(ep, package_path=str(pkg), inductor_configs=opts)
    print(f"compiled to {pkg} in {time.time() - t0:.0f} s", flush=True)


def write_test_batch(a, sh, model, pkg, sample, inputs):
    """The test batch and the package's outputs from Python (in batches of 2048 showers, as the C++ default)."""
    loaded = torch._inductor.aoti_load_package(str(pkg))
    out, eager = [], []
    with torch.no_grad():
        for s in range(0, len(sample), 2048):
            t = inputs(sample[s:s + 2048])
            out.append(loaded(*t))
            eager.append(model(*t))
    out, eager = torch.cat(out), torch.cat(eager)
    tin = inputs(sample)
    d = OUT / f"test_{a.species}_{a.readout}"
    d.mkdir(exist_ok=True)
    for name, t in zip(("b", "ix", "iy", "k", "e"), tin[:5]):
        t.cpu().numpy().tofile(d / f"{name}.bin")
    sh.pos.cpu().numpy().astype(np.float32).tofile(d / "pos.bin")
    out.cpu().numpy().astype(np.float32).tofile(d / f"expected_{a.task}.bin")
    truth = sh.momentum[sample] if a.task == "energy" else sh.theta[sample]
    np.asarray(truth, np.float64).tofile(d / f"truth_{a.task}.bin")
    (d / "meta.txt").write_text(f"{len(sample)} {tin[0].numel()}\n")
    print(f"test batch: {len(sample)} showers, {tin[0].numel()} cells; package vs eager max |d| "
          f"{float((out - eager).abs().max()):.2e}", flush=True)


if __name__ == "__main__":
    main()
