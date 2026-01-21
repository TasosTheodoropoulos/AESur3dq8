# AESur3dq8

A fast neural network surrogate model for generating gravitational waveforms from binary black hole mergers with mass ratio q ≤ 8 and aligned spins.

## Installation

```bash
# Clone the repository
git clone https://github.com/TasosTheodoropoulos/AESur3dq8.git
cd AESur3dq8

# Install dependencies with uv
uv sync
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

## Model Architecture

The model uses an autoencoder-based architecture:
- **Encoder**: Maps waveforms to a 64-dimensional latent space
- **Decoder**: Reconstructs waveforms from the latent space
- **Parameter Network**: Maps physical parameters (q, s1z, s2z) to the latent space

The amplitude and phase are modeled separately and combined to produce the complex waveform.

## Citation

If you use this model, please cite:

```bibtex
@article{AESur3dq8,
  title={AESur3dq8: Autoencoder-based Surrogate Model for Gravitational Waveforms},
  author={Theodoropoulos, Tasos},
  year={2026}
}
```

## License

MIT License
