# AESur3dq8

A fast autoencoder-based surrogate model for the (2,2) mode of gravitational waveforms from quasi-circular, non-precessing binary black hole mergers with mass ratio q ≤ 8 and aligned spins.

Paper: [arXiv:2602.00203](https://arxiv.org/abs/2602.00203) \
DOI: https://doi.org/10.1103/qqln-f8vy \
Phys. Rev. D 114, 083047 – Published 26 October, 2026


## Installation

```bash
# Clone the repository
git clone https://github.com/TasosTheodoropoulos/AESur3dq8.git
cd AESur3dq8

# Requires Python 3.10-3.14 (tested). Inference only needs numpy and torch.
# Install base dependencies (inference only)
uv sync

# With training dependencies
uv sync --extra training
```

## Quick Start

Generate a waveform with `uv run`:

```bash
uv run python generate_waveform.py --q 4.0 --s1z 0.5 --s2z -0.3
```

Or use in Python:

```python
import torch
from aesur3dq8 import AESur3dq8

# Load the model
model = AESur3dq8()

# Generate a waveform
# Parameters: q, s1z, s2z
waveform = model.generate(q=4.0, s1z=0.5, s2z=-0.3)
t = model.times  # time grid in units of M, t = 0 at the amplitude peak

# Many waveforms at once (columns: q, s1z, s2z)
import numpy as np
params = np.array([[1.5, 0.1, -0.2], [6.0, -0.5, 0.7]])
waveforms = model.generate_batch(params)  # shape (2, 8192)

# On GPU
model_gpu = AESur3dq8(device="cuda")
```

## Parameters

The model takes 3 input parameters:
- **q**: Mass ratio (1 ≤ q ≤ 8)
- **s1z**: Spin of primary black hole along orbital angular momentum (-0.8 ≤ s1z ≤ 0.8)
- **s2z**: Spin of secondary black hole along orbital angular momentum (-0.8 ≤ s2z ≤ 0.8)

## Output

The model outputs the complex (2,2) mode h = h₊ − i h× = A e^{iφ} as a NumPy array of 8192 samples:

- sampling interval dt = 0.5 M (4096 M window), in geometric units scaled by the total mass M
- amplitude peak placed 100 M before the end of the window (`model.times` runs from −3996 M to +99.5 M)
- initial phase set to zero

`generate(..., return_components=True)` returns `(amplitude, phase, waveform)`.

The model was trained on 125,000 NRHybSur3dq8 waveforms and fine-tuned on 253 SXS numerical-relativity simulations.

## ONNX models

ONNX exports of the same networks are in [`onnx/`](onnx/) for use without PyTorch, e.g. with ONNX Runtime (`uv sync --extra onnx`). They are not part of the installed package; see [`onnx/README.md`](onnx/README.md).

## Timing benchmark

```bash
uv run python benchmarks/benchmark_timing.py --backend torch --device cpu
uv run python benchmarks/benchmark_timing.py --backend torch --device cuda
uv run python benchmarks/benchmark_timing.py --backend onnx  --device cpu   # needs --extra onnx
```

## Training Your Own Model

### Training data

The NRHybSur3dq8 training set (125,000 waveforms on a uniform 50×50×50 grid in q, χ1z, χ2z; dt = 0.5 M; 8192 samples) can be regenerated with:

```bash
uv sync --extra dataset
uv run python training_scripts/generate_nrsur_dataset.py -o NRHybSur3dq8_dataset.hdf
```

The SXS fine-tuning set is built from the [SXS catalog](https://data.black-holes.org) with the [`sxs`](https://github.com/sxs-collaboration/sxs) package: (2,2) mode, 8192 samples at dt = 0.5 M, using the filters in `newest_utils.get_sxs_hm_data`.

### Training

Training scripts are provided in `training_scripts/`. Set the dataset locations first
(see `training_scripts/newest_utils.py` for the expected HDF5 layout):

```bash
export AESUR_NRHYBSUR_PATH=/path/to/NRHybSur3dq8_dataset.hdf
export AESUR_SXS_PATH=/path/to/sxs_waves_8192.h5
```

Then run the full pipeline (AE → full model → fine-tune → TorchScript/ONNX export → loss plot) with:

```bash
uv sync --extra training
bash training_scripts/job_01.sh
```

Or run each step individually:

```bash
cd training_scripts
# 1. Train amplitude and phase autoencoders on NRHybSur3dq8
uv run python ae_train.py -e 3000 -l 64 -b 256 --neurons-unit 128 --outdir outputs
# 2. Train the full (parameters -> waveform) models
uv run python full_model_train.py -e 3000 -l 64 -b 256 --neurons-full 128 --ae-dir outputs --outdir outputs
# 3. Fine-tune on SXS numerical-relativity data
uv run python fine_tuning.py -e 2000 -b 512 --lr 1e-5 --full-dir outputs --outdir outputs
# 4. Export to TorchScript / ONNX
uv run python convert_to_torch.py --model-dir outputs --out-dir outputs/torch --suffix fine_22
# 5. Plot the three-stage training history (from the CSVs written above)
uv run python plot_training_history.py --dir outputs
```

Hyperparameter searches with Optuna (`ae_optuna*.py`, legacy 2048-sample setup) need `uv sync --extra optuna`.

## License

MIT License
