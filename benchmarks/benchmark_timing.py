"""
Timing benchmark for AESur3dq8: time to generate N waveforms (amplitude +
phase networks, batched) with PyTorch or ONNX Runtime.

Usage (from the repository root):
    uv run python benchmarks/benchmark_timing.py --backend torch --device cpu
    uv run python benchmarks/benchmark_timing.py --backend torch --device cuda
    uv run python benchmarks/benchmark_timing.py --backend onnx  --device cuda   # needs onnxruntime(-gpu)

The torch backend uses the models shipped in the aesur3dq8 package.
Times only the network forward passes (not assembly of the complex waveform),
reporting the median over repeats after warm-up.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent

ap = argparse.ArgumentParser()
ap.add_argument("--backend", choices=["torch", "onnx"], default="torch")
ap.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
ap.add_argument("--onnx-dir", default=str(ROOT / "onnx"))
ap.add_argument("--chunk", type=int, default=20000, help="max batch size per forward pass")
ap.add_argument("--max-n", type=int, default=10**6)
args = ap.parse_args()

CHUNK = args.chunk
SIZES = [n for n in (10**2, 10**3, 10**4, 10**5, 10**6) if n <= args.max_n]
REPEATS = {10**2: 20, 10**3: 20, 10**4: 5, 10**5: 3, 10**6: 1}
rng = np.random.default_rng(0)


def random_params(n):
    # Model inputs: [1/q, chi1z, chi2z] within the training range.
    q = rng.uniform(1, 8, n)
    return np.column_stack([1 / q, rng.uniform(-0.8, 0.8, n),
                            rng.uniform(-0.8, 0.8, n)]).astype("float32")


if args.backend == "torch":
    import torch
    dev = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    print(f"torch {torch.__version__} | device {dev}")
    sys.path.insert(0, str(ROOT))
    from aesur3dq8 import AESur3dq8
    sur = AESur3dq8(device=str(dev))
    ma, mp = sur.model_ampl, sur.model_phase

    def run_once(params):
        acc = 0.0
        with torch.no_grad():
            for s in range(0, len(params), CHUNK):
                xb = torch.from_numpy(params[s:s + CHUNK]).to(dev)
                acc += float(ma(xb).sum()) + float(mp(xb).sum())  # forces CUDA sync
        return acc

    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize()

else:
    import onnxruntime as ort
    prov = (["CUDAExecutionProvider", "CPUExecutionProvider"] if args.device == "cuda"
            else ["CPUExecutionProvider"])
    sa = ort.InferenceSession(f"{args.onnx_dir}/full_model_ampl_fine_22.onnx", providers=prov)
    sp = ort.InferenceSession(f"{args.onnx_dir}/full_model_phase_fine_22.onnx", providers=prov)
    print(f"onnxruntime {ort.__version__} | providers {sa.get_providers()}")

    def run_once(params):
        acc = 0.0
        for s in range(0, len(params), CHUNK):
            xb = params[s:s + CHUNK]
            acc += float(sa.run(None, {"params": xb})[0].sum())
            acc += float(sp.run(None, {"params": xb})[0].sum())
        return acc

    def sync():
        pass


# Warm-up
run_once(random_params(min(CHUNK, max(SIZES)))); sync()
run_once(random_params(128)); sync()

print(f"\n{'N':>9s} {'time (ms)':>12s}  {'per-wf (ms)':>12s}")
results = {}
for n in SIZES:
    params = random_params(n)
    run_once(params); sync()
    ts = []
    for _ in range(REPEATS[n]):
        t0 = time.perf_counter()
        run_once(params); sync()
        ts.append(time.perf_counter() - t0)
    results[n] = np.median(ts) * 1000.0
    print(f"{n:>9d} {results[n]:>12.2f}  {results[n] / n:>12.5f}")

fmt = lambda ms: (f"{ms:.2g}" if ms < 10 else f"{ms:.0f}")
print(f"\nAESur3dq8 {args.backend}/{args.device} (ms): " + "  ".join(fmt(results[n]) for n in SIZES))
