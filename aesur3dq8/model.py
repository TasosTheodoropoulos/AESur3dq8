"""
AESur3dq8 Model: Autoencoder-based Surrogate for gravitational waveforms.

Reference: A. Theodoropoulos et al., "An autoencoder-based surrogate waveform
model for quasi-circular binary-black-hole mergers", arXiv:2602.00203.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# Waveform grid used for training (NRHybSur3dq8 / SXS, (2,2) mode):
#   dt = 0.5 M, 8192 samples (4096 M window), amplitude peak 100 M before the end.
DT = 0.5
N_SAMPLES = 8192
T_AFTER_PEAK = 100.0

Q_RANGE = (1.0, 8.0)
CHI_RANGE = (-0.8, 0.8)


class FullModelPyTorch(nn.Module):
    """
    PyTorch implementation of the full (generative) model. The shipped weights
    (``models/full_model_{ampl,phase}_fine.pth``) are state dicts for this class.

    Mapping network: 3 -> 128 -> 512 -> 512 -> 128 -> 64 (latent)
    Decoder:         64 -> 128 -> 256 -> 512 -> 1024 -> 8192
    All hidden layers use LeakyReLU(0.2); latent and output layers are linear.
    """

    def __init__(self, n_out: int = N_SAMPLES):
        super().__init__()
        self.fc = nn.ModuleList([
            nn.Linear(3, 128), nn.Linear(128, 512), nn.Linear(512, 512),
            nn.Linear(512, 128), nn.Linear(128, 64),
        ])
        self.dec = nn.ModuleList([
            nn.Linear(64, 128), nn.Linear(128, 256), nn.Linear(256, 512),
            nn.Linear(512, 1024), nn.Linear(1024, n_out),
        ])
        self.act = nn.LeakyReLU(negative_slope=0.2)

    def forward(self, x):
        for i, layer in enumerate(self.fc):
            x = layer(x)
            if i < len(self.fc) - 1:
                x = self.act(x)
        for i, layer in enumerate(self.dec):
            x = layer(x)
            if i < len(self.dec) - 1:
                x = self.act(x)
        return x


MODEL_DIR = Path(__file__).parent / "models"


def _load_model(component: str, device: torch.device) -> FullModelPyTorch:
    """Load the fine-tuned amplitude or phase network from its state dict."""
    state = torch.load(
        MODEL_DIR / f"full_model_{component}_fine.pth",
        map_location=device,
        weights_only=True,
    )
    model = FullModelPyTorch(n_out=state["dec.4.weight"].shape[0])
    model.load_state_dict(state)
    return model.to(device).eval()


def _validate(q, s1z, s2z):
    q, s1z, s2z = np.asarray(q), np.asarray(s1z), np.asarray(s2z)
    if np.any((q < Q_RANGE[0]) | (q > Q_RANGE[1])):
        raise ValueError(f"Mass ratio q must be in {list(Q_RANGE)}")
    for name, s in (("s1z", s1z), ("s2z", s2z)):
        if np.any((s < CHI_RANGE[0]) | (s > CHI_RANGE[1])):
            raise ValueError(f"Spin {name} must be in {list(CHI_RANGE)}")


class AESur3dq8:
    """
    AESur3dq8: Fast gravitational waveform surrogate model.

    Generates the (2,2) mode of non-precessing, quasi-circular binary black
    hole mergers with mass ratio 1 <= q <= 8 and aligned spins |s1z|, |s2z| <= 0.8.

    Output: complex h_22 = A exp(-i phi) sampled at dt = 0.5 M (8192 samples,
    4096 M), in geometric units scaled by total mass, with the amplitude peak
    100 M before the end of the window and initial phase set to zero.

    Example:
        >>> model = AESur3dq8()
        >>> waveform = model.generate(q=4.0, s1z=0.5, s2z=-0.3)
        >>> t = model.times  # in units of M, t = 0 at the amplitude peak
    """

    def __init__(self, device: str = "cpu"):
        """
        Args:
            device: Device to run on ("cpu" or "cuda")
        """
        self.device = torch.device(device)
        self.norm = 100  # Phase normalisation factor used in training

        self.model_ampl = _load_model("ampl", self.device)
        self.model_phase = _load_model("phase", self.device)
        self.n_samples = self.model_ampl.dec[-1].out_features
        self.dt = DT

    @property
    def times(self) -> np.ndarray:
        """Time grid in units of total mass M, with t = 0 at the amplitude peak."""
        return (np.arange(self.n_samples) - self.n_samples) * self.dt + T_AFTER_PEAK

    @staticmethod
    def _compute_params(q, s1z, s2z) -> np.ndarray:
        """
        Convert physical parameters to model input format [1/q, s1z, s2z].

        Args:
            q: Mass ratio (m1/m2, where m1 >= m2), 1 <= q <= 8
            s1z: Spin of primary BH along angular momentum
            s2z: Spin of secondary BH along angular momentum
        """
        q, s1z, s2z = np.broadcast_arrays(
            np.asarray(q, dtype=np.float64),
            np.asarray(s1z, dtype=np.float64),
            np.asarray(s2z, dtype=np.float64),
        )
        return np.stack([1.0 / q, s1z, s2z], axis=-1).astype(np.float32)

    @torch.no_grad()
    def _run(self, model_params: np.ndarray, batch_size: int, return_components: bool):
        # Phase is stored as: phase_stored = -unwrap(angle(h)) / norm (zeroed at t0),
        # so h = amp * exp(1j * phase) with phase = -phase_stored * norm.
        n = len(model_params)
        waveform = np.empty((n, self.n_samples), dtype=np.complex64)
        if return_components:
            amplitude = np.empty((n, self.n_samples), dtype=np.float32)
            phase = np.empty((n, self.n_samples), dtype=np.float32)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            x = torch.from_numpy(model_params[start:end]).to(self.device)
            amp = self.model_ampl(x)
            phi = -self.norm * self.model_phase(x)
            waveform[start:end] = torch.polar(amp, phi).cpu().numpy()
            if return_components:
                amplitude[start:end] = amp.cpu().numpy()
                phase[start:end] = phi.cpu().numpy()
        if return_components:
            return amplitude, phase, waveform
        return waveform

    def generate(
        self,
        q: float,
        s1z: float = 0.0,
        s2z: float = 0.0,
        return_components: bool = False,
    ):
        """
        Generate a gravitational waveform.

        Args:
            q: Mass ratio (1 <= q <= 8)
            s1z: Spin of primary BH (-0.8 <= s1z <= 0.8)
            s2z: Spin of secondary BH (-0.8 <= s2z <= 0.8)
            return_components: If True, return (amplitude, phase, complex_waveform)

        Returns:
            Complex waveform array of shape (n_samples,), or a tuple
            (amplitude, phase, waveform) if return_components=True, where
            waveform = amplitude * exp(1j * phase).
        """
        _validate(q, s1z, s2z)
        params = self._compute_params(q, s1z, s2z).reshape(1, 3)
        out = self._run(params, batch_size=1, return_components=return_components)
        if return_components:
            return tuple(o[0] for o in out)
        return out[0]

    def generate_batch(
        self,
        params: np.ndarray,
        batch_size: int = 10000,
        return_components: bool = False,
    ):
        """
        Generate waveforms for a batch of parameters.

        Args:
            params: Array of shape (N, 3) with columns [q, s1z, s2z]
            batch_size: Maximum batch size for internal processing (default: 10000)
            return_components: If True, return (amplitude, phase, complex_waveform)

        Returns:
            Complex waveform array of shape (N, n_samples)
        """
        params = np.atleast_2d(np.asarray(params, dtype=np.float64))
        if params.shape[-1] != 3:
            raise ValueError(f"params must have shape (N, 3), got {params.shape}")
        _validate(params[:, 0], params[:, 1], params[:, 2])
        model_params = self._compute_params(params[:, 0], params[:, 1], params[:, 2])
        return self._run(model_params, batch_size=batch_size,
                         return_components=return_components)
