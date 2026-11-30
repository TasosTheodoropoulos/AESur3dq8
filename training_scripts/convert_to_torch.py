"""
Convert the LASTCHECK full models (params -> waveform) from Keras to
PyTorch (JIT .pt + state-dict .pth) and ONNX (.onnx), with numerical
consistency checks Keras vs PyTorch vs ONNX Runtime.

Architecture read from lastcheck/full_model_ampl_22.keras:
  Mapping:  3 -> 128 -> 512 -> 512 -> 128 -> 64   (all Leaky ReLU, latent Linear)
  Decoder: 64 -> 128 -> 256 -> 512 -> 1024 -> 8192 (Leaky ReLU, output Linear)
NOTE vs the old converter: first mapping layer is Leaky ReLU (not linear),
and the decoder output is 8192 (not 2048).

Run:
    CUDA_VISIBLE_DEVICES="" uv run python convert_lastcheck_pt_onnx.py \
        --model-dir lastcheck --out-dir lastcheck_torch --suffix 22
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import argparse
import numpy as np
import torch
import torch.nn as nn
import tensorflow as tf

ap = argparse.ArgumentParser()
ap.add_argument("--model-dir", default="lastcheck")
ap.add_argument("--out-dir", default="lastcheck_torch")
ap.add_argument("--suffix", default="22", help="e.g. 22 (non-fine) or fine_22")
args = ap.parse_args()
os.makedirs(args.out_dir, exist_ok=True)
LEAK = 0.2  # Keras activation='leaky_relu' default negative_slope


class FullModel(nn.Module):
    """params(3) -> mapping -> latent(64) -> decoder -> waveform(8192)."""

    def __init__(self):
        super().__init__()
        self.fc = nn.ModuleList([
            nn.Linear(3, 128), nn.Linear(128, 512), nn.Linear(512, 512),
            nn.Linear(512, 128), nn.Linear(128, 64),           # latent (linear)
        ])
        self.dec = nn.ModuleList([
            nn.Linear(64, 128), nn.Linear(128, 256), nn.Linear(256, 512),
            nn.Linear(512, 1024), nn.Linear(1024, 8192),        # output (linear)
        ])
        self.act = nn.LeakyReLU(LEAK)

    def forward(self, x):
        for i, l in enumerate(self.fc):
            x = l(x)
            if i < len(self.fc) - 1:          # all but latent
                x = self.act(x)
        for i, l in enumerate(self.dec):
            x = l(x)
            if i < len(self.dec) - 1:          # all but output
                x = self.act(x)
        return x


def copy_weights(keras_model, torch_model):
    kl = [l for l in keras_model.layers if l.get_weights()]
    dec = keras_model.get_layer("decoder")
    kl = [l for l in kl if l.name != "decoder"] + [l for l in dec.layers if l.get_weights()]
    tl = list(torch_model.fc) + list(torch_model.dec)
    assert len(kl) == len(tl), f"layer count {len(kl)} vs {len(tl)}"
    for klayer, tlayer in zip(kl, tl):
        w, b = klayer.get_weights()
        tlayer.weight.data = torch.tensor(w.T, dtype=torch.float32)
        tlayer.bias.data = torch.tensor(b, dtype=torch.float32)


for comp in ["ampl", "phase"]:
    print(f"\n=== {comp.upper()} ===")
    kpath = os.path.join(args.model_dir, f"full_model_{comp}_{args.suffix}.keras")
    km = tf.keras.models.load_model(kpath, compile=False)
    tm = FullModel().eval()
    copy_weights(km, tm)

    # Consistency: Keras vs PyTorch
    x = np.random.randn(16, 3).astype("float32")
    ky = km.predict(x, verbose=0)
    with torch.no_grad():
        ty = tm(torch.from_numpy(x)).numpy()
    print(f"Keras vs PyTorch  max|Δ| = {np.abs(ky - ty).max():.2e}")

    # Save PyTorch JIT + state dict
    ex = torch.randn(1, 3)
    jit = torch.jit.trace(tm, ex)
    pt = os.path.join(args.out_dir, f"full_model_{comp}_{args.suffix}_jit.pt")
    torch.jit.save(jit, pt)
    torch.save(tm.state_dict(), pt.replace("_jit.pt", ".pth"))

    # Export ONNX (dynamic batch) + verify with ONNX Runtime
    onnx_path = os.path.join(args.out_dir, f"full_model_{comp}_{args.suffix}.onnx")
    torch.onnx.export(
        tm, ex, onnx_path,
        input_names=["params"], output_names=["waveform"],
        dynamic_axes={"params": {0: "N"}, "waveform": {0: "N"}},
        opset_version=17,
    )
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    oy = sess.run(None, {"params": x})[0]
    print(f"PyTorch vs ONNX   max|Δ| = {np.abs(ty - oy).max():.2e}")
    print(f"Saved: {pt}\n       {pt.replace('_jit.pt', '.pth')}\n       {onnx_path}")

print("\nDONE.")
