"""A v3 momentum network body as a TensorRT engine (ONNX -> TensorRT 10), checked on the whole test split.

The body is everything after the token building and the neighbour search (cell tokens, the three x-y blocks, the slice
tokens, the z transformer, the head); those two steps stay in PyTorch (TensorRT 10 has no searchsorted or unique layer,
and its TopK sorts at most 3,840 values). The body is XYClsZReg.forward written on plain tensors, with two changes
TensorRT needs and that compute the same thing: index_add becomes scatter_add (ScatterElements with add runs as a
TensorRT plugin; ScatterND with a reduction is not supported), and hypot becomes sqrt(x^2 + y^2) (no ONNX export of
hypot).

  --precision fp32: an FP32 network, TF32 matrix products allowed.
  --precision bf16: exported under BF16 autocast as the networks run in PyTorch, built as a strongly typed network (so
                    the sums stay in FP32). Letting TensorRT pick the precision per layer instead (the BF16 or FP16
                    builder flag) was tried: it was slower (2,700 and 1,000 pion showers/s) and wrong (sigma68 9.4 %,
                    NaN with FP16).

Writes the ONNX file and the engine to lib/cache/v3/trt/, the accuracy on the whole test split and the throughput on the
seed-0 sample of 32,768 test showers (as v3_speed_opt.py) to readout/results/v3/speed_trt_<species>.json (--out: another
file), and with --dump the body inputs of 16,384 sample showers for the C++ runner (lib/cpp/v3_trt).

Needs TensorRT 10 for Python, e.g. pip install --target <dir> tensorrt-cu12 onnx onnxscript, then
  PYTHONPATH=<dir> LD_LIBRARY_PATH=<dir>/tensorrt_libs python lib/scripts/v3_export_trt.py --species pion --readout 60
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v3_export_aoti as X                                    # noqa: E402
import v3_train as v                                          # noqa: E402
from lib.readout import net3, xyclsz                          # noqa: E402
from lib.readout.net3 import SparseFactorisedSegNet as SF     # noqa: E402

OUT = v.CK / "trt"
NAMES = ["feats", "gidx", "tok_c", "tok_b", "geo_c", "nshow"]
torch.backends.mha.set_fastpath_enabled(False)               # the plain transformer ops, not the fused inference kernel


def seg_sum(n, idx, src):
    """index_add as scatter_add (ScatterElements with add: TensorRT supports it through its plugin, ScatterND with a
    reduction it does not)."""
    if src.dim() == 1:
        return src.new_zeros(n).scatter_add(0, idx, src)
    return src.new_zeros((n, src.shape[1])).scatter_add(0, idx[:, None].expand(-1, src.shape[1]), src)


class Core(nn.Module):
    """XYClsZReg.forward with the token dict replaced by plain tensors (all shapes dynamic in T and B)."""

    def __init__(self, net, C):
        super().__init__()
        self.net, self.C = net, C

    def forward(self, feats, gidx, tok_c, tok_b, geo_c, nshow):
        net, C, d = self.net, self.C, self.net.d
        B = nshow.shape[0]
        T = feats.shape[0]
        E, z, x, y = feats[:, 0], feats[:, 2], feats[:, 4], feats[:, 5]
        h = net.token(feats)
        for blk in net.xy:
            xn = blk.norm(h)
            xg = torch.cat([xn, xn.new_zeros(1, d)]).index_select(0, gidx).reshape(T, -1)
            g, bb = blk.film(geo_c).index_select(0, tok_c).chunk(2, 1)
            h = h + blk.lin2(nn.functional.silu(blk.lin1(xg) * (1 + g) + bb))
        sid = tok_b * C + tok_c
        n_sl = B * C
        s = net.score(h).squeeze(1).float()
        smax = s.new_full((n_sl,), -1e30).scatter_reduce(0, sid, s, reduce="amax", include_self=True)
        w = torch.exp(s - smax[sid])
        wsum = seg_sum(n_sl, sid, w)
        a = (w / wsum[sid].clamp_min(1e-30)).to(h.dtype)
        pooled = seg_sum(n_sl, sid, a[:, None] * h)
        Es = seg_sum(n_sl, sid, E)
        cx = seg_sum(n_sl, sid, E * x) / Es.clamp_min(1e-12)
        cy = seg_sum(n_sl, sid, E * y) / Es.clamp_min(1e-12)
        r2 = seg_sum(n_sl, sid, E * ((x - cx[sid]) ** 2 + (y - cy[sid]) ** 2)) / Es.clamp_min(1e-12)
        nc = seg_sum(n_sl, sid, torch.ones_like(E))
        phys = torch.stack([torch.log1p(Es), cx, cy, r2.sqrt(), torch.log1p(nc)], 1).to(h.dtype)
        cls = net.slice_in(torch.cat([pooled, phys], 1))
        seq = cls.view(B, C, d) + net.z_pos(geo_c)[None]
        empty = (nc == 0).view(B, C)
        first = empty[:, :1] & ~empty.all(1, keepdim=True)
        empty = torch.cat([first, empty[:, 1:]], 1)
        ctx = net.z(seq, src_key_padding_mask=empty)
        att = net.pool(ctx).squeeze(-1).float().masked_fill(empty, -1e30).softmax(1)
        pooled_e = (att[..., None] * ctx.float()).sum(1)
        Ee = seg_sum(B, tok_b, E)
        wgt = E / Ee.clamp_min(1e-12)[tok_b]
        ex = seg_sum(B, tok_b, wgt * x)
        ey = seg_sum(B, tok_b, wgt * y)
        zb = seg_sum(B, tok_b, wgt * z)
        zs = seg_sum(B, tok_b, wgt * (z - zb[tok_b]) ** 2).clamp_min(0).sqrt()
        n = seg_sum(B, tok_b, torch.ones_like(E))
        theta = torch.atan2(torch.sqrt(ex * ex + ey * ey), (xyclsz.Z_FIRST_MM + zb * xyclsz.N_LAYERS * xyclsz.PITCH_MM) / 1000.0)
        ev = torch.stack([torch.log1p(Ee), ex, ey, zb, zs, theta, torch.log1p(n)], 1)
        with torch.autocast("cuda", enabled=False):
            return net.head(torch.cat([pooled_e, ev], 1)).squeeze(1)


class AmpCore(nn.Module):
    """Core under BF16 autocast: the casts land in the graph, for a strongly typed TensorRT network."""

    def __init__(self, core):
        super().__init__()
        self.core = core

    def forward(self, feats, gidx, tok_c, tok_b, geo_c, nshow):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.core(feats, gidx, tok_c, tok_b, geo_c, nshow).float()


def core_inputs(tb, pos, C):
    """The Core inputs from a token dict (token building and neighbour search, done in PyTorch)."""
    tw = tb["tower"]
    x = pos[0][tb["tower_ix"][tw], tb["tower_iy"][tw]].float()
    y = pos[1][tb["tower_ix"][tw], tb["tower_iy"][tw]].float()
    feats = torch.stack([tb["E"], tb["dens"], tb["z"], tb["w"], x, y], 1).contiguous()
    net3.FAST_INFERENCE = True
    idx, valid = SF.neighbours(tb, tw)
    T = feats.shape[0]
    gidx = torch.where(valid, idx, T).reshape(-1).contiguous()
    B = tb["B"]
    return (feats, gidx, tb["tok_c"].contiguous(), tb["tok_b"].contiguous(), tb["geo_c"].contiguous(),
            torch.zeros(B, dtype=torch.int64, device=feats.device))




def s68(rel):
    return 100 * (np.quantile(rel, 0.84) - np.quantile(rel, 0.16)) / 2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--species", default="pion", choices=("proton", "pion", "electron"))
    ap.add_argument("--readout", default="60")
    ap.add_argument("--precision", default="fp32", choices=("fp32", "bf16"))
    ap.add_argument("--batch", type=int, default=512,
                    help="showers per batch (with 2048 the FP32 engine failed to allocate its GPU memory at run time)")
    ap.add_argument("--dump", action="store_true", help="also write the inputs of 16,384 sample showers for lib/cpp/v3_trt")
    ap.add_argument("--out", default=None, help="output JSON (default: lib/readout/results/v3/speed_trt_<species>.json)")
    a = ap.parse_args()
    import tensorrt as trt
    torch.backends.cuda.matmul.allow_tf32 = True
    sp, ro, bs = a.species, a.readout, a.batch
    sh = v.Showers(sp)
    cuts = np.concatenate([[0], np.cumsum(v.READOUTS[ro])])
    C = len(cuts) - 1
    net = v.make_model("energy", C)
    net.load_state_dict(torch.load(v.CK / sp / f"energy_{ro}.pt", map_location="cuda"))
    net.eval()
    core = Core(net, C).eval()
    sample = np.random.default_rng(0).permutation(np.flatnonzero(sh.split == 2))

    def inputs(ids):
        b, ix, iy, k, e = sh.rows(torch.as_tensor(ids, device="cuda"))
        return core_inputs(X.tokens(b, ix, iy, k, e, len(ids), cuts), sh.pos, C)

    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"{sp}_energy_{ro}_{a.precision}"
    onnx_path, eng_path = OUT / f"{tag}.onnx", OUT / f"{tag}.engine"
    with torch.no_grad():
        ex = inputs(sample[:128])
        ref = net(X.tokens(*sh.rows(torch.as_tensor(sample[:128], device="cuda")), 128, cuts), sh.pos).float()
        print(f"body vs network (FP32, PyTorch): max |d| {float((core(*ex) - ref).abs().max()):.2e}", flush=True)
        T, G, Bd = torch.export.Dim("T", min=2), torch.export.Dim("G", min=18), torch.export.Dim("B", min=2)
        torch.onnx.export(AmpCore(core) if a.precision == "bf16" else core, ex, str(onnx_path), dynamo=True,
                          dynamic_shapes=({0: T}, {0: G}, {0: T}, {0: T}, None, {0: Bd}), opset_version=20,
                          input_names=NAMES, output_names=["out"], external_data=False)

    logger = trt.Logger(trt.Logger.WARNING)
    trt.init_libnvinfer_plugins(logger, "")
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED) if a.precision == "bf16" else 0
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        raise SystemExit("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 40 << 30)
    if a.precision == "fp32":
        cfg.set_flag(trt.BuilderFlag.TF32)
    prof = builder.create_optimization_profile()
    mid, big = inputs(sample[:bs]), inputs(sample[:2 * bs])
    tmax, bmax = int(big[0].shape[0] * 1.3), big[-1].shape[0]        # consistent maxima: gidx is 9 T long
    hi = [(tmax, 6), (9 * tmax,), (tmax,), (tmax,), tuple(big[4].shape), (bmax,)]
    for name, lo_t, opt_t, h in zip(NAMES, ex, mid, hi):
        prof.set_shape(name, tuple(lo_t.shape), tuple(opt_t.shape), h)
    cfg.add_optimization_profile(prof)
    t0 = time.time()
    plan = builder.build_serialized_network(network, cfg)
    if plan is None:
        raise SystemExit("engine build failed")
    eng_path.write_bytes(bytes(plan))
    print(f"engine built in {time.time() - t0:.0f} s: {eng_path}", flush=True)
    del mid, big
    engine = trt.Runtime(logger).deserialize_cuda_engine(eng_path.read_bytes())
    ctx = engine.create_execution_context()
    stream = torch.cuda.Stream()
    torch.cuda.empty_cache()

    def run(inp):
        for nm, t in zip(NAMES, inp):
            if not ctx.set_input_shape(nm, tuple(t.shape)):
                raise RuntimeError(f"{nm} {tuple(t.shape)} is outside the engine's shape profile")
            ctx.set_tensor_address(nm, t.data_ptr())
        out = torch.empty(inp[-1].shape[0], dtype=torch.float32, device="cuda")
        ctx.set_tensor_address("out", out.data_ptr())
        stream.wait_stream(torch.cuda.current_stream())        # the inputs are made on PyTorch's stream
        if not ctx.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        stream.synchronize()
        return out

    # accuracy on the whole test split: against the truth and against the body in PyTorch (FP32)
    ids = np.flatnonzero(sh.split == 2)
    o, r = [], []
    with torch.no_grad():
        for s in range(0, len(ids), bs):
            inp = inputs(ids[s:s + bs])
            o.append(run(inp).double().cpu())
            r.append(core(*inp).double().cpu())
    o, r = torch.cat(o).numpy(), torch.cat(r).numpy()
    p = sh.momentum[ids]
    d = np.abs(np.exp(o - r) - 1) * 100
    acc = dict(sigma68_trt=s68(np.exp(o) / p - 1), sigma68_pytorch_fp32=s68(np.exp(r) / p - 1),
               nan=int(np.isnan(o).sum()), share_differing_1pct=float((d > 1).mean()), max_difference_pct=float(d.max()))
    print(f"{tag}: sigma68 TensorRT {acc['sigma68_trt']:.3f} % vs PyTorch FP32 {acc['sigma68_pytorch_fp32']:.3f} %; "
          f"differs by > 1 %: {100 * acc['share_differing_1pct']:.3f} % of the showers", flush=True)

    # throughput on the 32,768-shower sample: the engine alone, and with the token building + neighbours in PyTorch
    batches = [sample[s:s + bs] for s in range(0, 32768, bs)]
    pre = [inputs(bt) for bt in batches]

    def timed(fn):
        fn()
        rates = []
        for _ in range(3):
            torch.cuda.synchronize()
            t0 = time.time()
            fn()
            torch.cuda.synchronize()
            rates.append(32768 / (time.time() - t0))
        return float(np.median(rates)), [round(r) for r in rates]

    engine_only, runs_engine = timed(lambda: [run(x) for x in pre])
    pre.clear()
    with torch.no_grad():
        e2e, runs_e2e = timed(lambda: [run(inputs(bt)) for bt in batches])
    print(f"{tag}: engine only {engine_only:,.0f} showers/s; with token building and neighbours {e2e:,.0f}/s", flush=True)

    res = Path(a.out) if a.out else v.RES / f"speed_trt_{sp}.json"
    allr = json.loads(res.read_text()) if res.exists() else {}
    allr[f"energy|{ro}|{a.precision}"] = dict(batch=bs, engine_only_per_s=engine_only, end_to_end_per_s=e2e,
                                              runs_engine_only=runs_engine, runs_end_to_end=runs_e2e, **acc,
                                              date=time.strftime("%Y-%m-%d"))
    res.write_text(json.dumps(allr, indent=1))

    if a.dump:
        dd = OUT / f"cpp_{tag}"
        dd.mkdir(exist_ok=True)
        n = 16384
        outs = []
        with open(dd / "batches.bin", "wb") as f, torch.no_grad():
            for s0 in range(0, n, bs):
                inp = inputs(sample[s0:s0 + bs])
                np.array([inp[0].shape[0], inp[-1].shape[0]], np.int64).tofile(f)
                for t in inp[:4]:
                    t.cpu().numpy().tofile(f)
                outs.append(run(inp).cpu().numpy())
            inp[4].cpu().numpy().astype(np.float32).tofile(dd / "geo_c.bin")
        np.concatenate(outs).astype(np.float32).tofile(dd / "expected.bin")
        np.asarray(sh.momentum[sample[:n]], np.float64).tofile(dd / "truth.bin")
        (dd / "meta.txt").write_text(f"{n} {bs} {C}\n")
        print(f"C++ batches written to {dd}", flush=True)


if __name__ == "__main__":
    main()
