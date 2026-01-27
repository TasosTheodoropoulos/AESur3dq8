# AESur3dq8

A fast neural network surrogate model for generating gravitational waveforms from binary black hole mergers with mass ratio q ≤ 8 and aligned spins.

## Installation

```bash
# Clone the repository
git clone https://github.com/TasosTheodoropoulos/AESur3dq8.git
cd AESur3dq8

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
# Parameters: [1/Mchirp, eta, chi_eff]
waveform = model.generate(q=4.0, s1z=0.5, s2z=-0.3)
```

## Parameters

The model takes 3 input parameters:
- **q**: Mass ratio (1 ≤ q ≤ 8)
- **s1z**: Spin of primary black hole along orbital angular momentum (-0.8 ≤ s1z ≤ 0.8)
- **s2z**: Spin of secondary black hole along orbital angular momentum (-0.8 ≤ s2z ≤ 0.8)

## Output

The model outputs a complex gravitational waveform (2,2) mode with 2048 samples, representing the last ~2 solar masses of time before merger.

## Training Your Own Model

Training scripts are provided in `training_scripts/`. Run the full pipeline with:

```bash
uv run bash training_scripts/job_01.sh
```

Or run each step individually:

```bash
# 1. Train autoencoder
uv run python training_scripts/ae_train.py -e 3000 -l 64 -b 1024

# 2. Train full surrogate
uv run python training_scripts/full_model_train.py -e 3000 -l 64 -b 1024

# 3. Fine-tune on NR data
uv run python training_scripts/fine_tuning.py -e 1000 --lr 0.00001
```

See `training_scripts/newest_utils.py` for the expected data format.

## License

MIT License
