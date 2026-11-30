# ONNX models

ONNX exports of the fine-tuned AESur3dq8 networks (same weights as
`aesur3dq8/models/*.pth`), for use without PyTorch, e.g. with ONNX Runtime.

| File | Output |
|---|---|
| `full_model_ampl_fine_22.onnx` | amplitude A, shape (N, 8192) |
| `full_model_phase_fine_22.onnx` | stored phase φ_s, shape (N, 8192) |

Each `.onnx` file keeps its weights in the `.onnx.data` file next to it. Keep both files together and don't rename them.

- Input `params`: float32, shape (N, 3) = [1/q, χ1z, χ2z], with 1 ≤ q ≤ 8 and |χ| ≤ 0.8.
- Waveform: h = A · exp(−1j · 100 · φ_s), at dt = 0.5 M, with the amplitude peak 100 M before the end.

```python
import numpy as np, onnxruntime as ort
sa = ort.InferenceSession("onnx/full_model_ampl_fine_22.onnx")
sp = ort.InferenceSession("onnx/full_model_phase_fine_22.onnx")
x = np.array([[1 / 4.0, 0.5, -0.3]], dtype=np.float32)
A = sa.run(None, {"params": x})[0]
h = A * np.exp(-1j * 100 * sp.run(None, {"params": x})[0])
```
