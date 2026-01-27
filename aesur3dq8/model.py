"""
AESur3dq8 Model: Autoencoder-based Surrogate for gravitational waveforms.
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path


class FullModelPyTorch(nn.Module):
    """
    PyTorch implementation of the full model architecture.
    Architecture:
    - Encoder: 3 -> 128 -> 512 -> 512 -> 128 -> 64 (latent)
    - Decoder: 64 -> 128 -> 256 -> 512 -> 1024 -> 2048
    """

    def __init__(self):
        super(FullModelPyTorch, self).__init__()

        # Encoder layers (from input parameters to latent space)
        self.fc1 = nn.Linear(3, 128)
        self.fc2 = nn.Linear(128, 512)
        self.fc3 = nn.Linear(512, 512)
        self.fc4 = nn.Linear(512, 128)
        self.fc5 = nn.Linear(128, 64)  # latent_space

        # Decoder layers (from latent space to waveform)
        self.dec1 = nn.Linear(64, 128)
        self.dec2 = nn.Linear(128, 256)
        self.dec3 = nn.Linear(256, 512)
        self.dec4 = nn.Linear(512, 1024)
        self.dec5 = nn.Linear(1024, 2048)

        # Activation - LeakyReLU with alpha=0.2 (TensorFlow/Keras default)
        self.leaky_relu = nn.LeakyReLU(negative_slope=0.2)

    def forward(self, x):
        # Encoder
        x = self.fc1(x)
        x = self.leaky_relu(self.fc2(x))
        x = self.leaky_relu(self.fc3(x))
        x = self.leaky_relu(self.fc4(x))
        x = self.fc5(x)  # latent

        # Decoder
        x = self.leaky_relu(self.dec1(x))
        x = self.leaky_relu(self.dec2(x))
        x = self.leaky_relu(self.dec3(x))
        x = self.leaky_relu(self.dec4(x))
        x = self.dec5(x)

        return x


class AESur3dq8:
    """
    AESur3dq8: Fast gravitational waveform surrogate model.
    
    Generates gravitational waveforms for binary black hole mergers
    with mass ratio q <= 8 and aligned spins |s1z|, |s2z| <= 0.8.
    
    Example:
        >>> model = AESur3dq8()
        >>> waveform = model.generate(q=4.0, s1z=0.5, s2z=-0.3)
    """

    def __init__(self, device: str = "cpu"):
        """
        Initialize the model.
        
        Args:
            device: Device to run on ("cpu" or "cuda")
        """
        self.device = torch.device(device)
        self.norm = 100  # Phase normalization factor
        
        # Load JIT models
        model_dir = Path(__file__).parent / "models"
        
        self.model_ampl = torch.jit.load(
            model_dir / "full_model_ampl_fine_jit.pt",
            map_location=self.device
        )
        self.model_phase = torch.jit.load(
            model_dir / "full_model_phase_fine_jit.pt",
            map_location=self.device
        )
        
        self.model_ampl.eval()
        self.model_phase.eval()

    def _compute_params(self, q: float, s1z: float, s2z: float) -> np.ndarray:
        """
        Convert physical parameters to model input format.
        
        Args:
            q: Mass ratio (m1/m2, where m1 >= m2), 1 <= q <= 8
            s1z: Spin of primary BH along angular momentum
            s2z: Spin of secondary BH along angular momentum
            
        Returns:
            Array of [1/q, s1z, s2z] - the format expected by the trained model
        """
        # Model was trained with params = [1/q, s1z, s2z]
        # See full_model_train.py line 47: params_app[:, 0] = 1 / params_app[:, 0]
        return np.array([1.0 / q, s1z, s2z], dtype=np.float32)

    @torch.no_grad()
    def generate(
        self, 
        q: float, 
        s1z: float = 0.0, 
        s2z: float = 0.0,
        return_components: bool = False
    ) -> np.ndarray:
        """
        Generate a gravitational waveform.
        
        Args:
            q: Mass ratio (1 <= q <= 8)
            s1z: Spin of primary BH (-0.8 <= s1z <= 0.8)
            s2z: Spin of secondary BH (-0.8 <= s2z <= 0.8)
            return_components: If True, return (amplitude, phase, complex_waveform)
            
        Returns:
            Complex waveform array of shape (2048,)
            Or tuple of (amplitude, phase, waveform) if return_components=True
        """
        # Validate inputs
        if not 1.0 <= q <= 8.0:
            raise ValueError(f"Mass ratio q must be in [1, 8], got {q}")
        if not -0.8 <= s1z <= 0.8:
            raise ValueError(f"Spin s1z must be in [-0.8, 0.8], got {s1z}")
        if not -0.8 <= s2z <= 0.8:
            raise ValueError(f"Spin s2z must be in [-0.8, 0.8], got {s2z}")
        
        # Compute model inputs
        params = self._compute_params(q, s1z, s2z)
        params_tensor = torch.FloatTensor(params).unsqueeze(0).to(self.device)
        
        # Run inference
        amplitude = self.model_ampl(params_tensor).cpu().numpy()[0]
        phase = self.model_phase(params_tensor).cpu().numpy()[0]
        
        # Reconstruct complex waveform
        # Phase is stored as: phase_stored = -1 * unwrap(angle(h)) / norm
        # To get original: h = amp * exp(1j * angle) = amp * exp(-1j * phase_stored * norm)
        waveform = amplitude * np.exp(-1j * phase * self.norm)
        
        if return_components:
            # Return the actual phase (not the stored negative phase)
            return amplitude, -phase * self.norm, waveform
        return waveform

    @torch.no_grad()
    def generate_batch(
        self, 
        params: np.ndarray,
        batch_size: int = 10000
    ) -> np.ndarray:
        """
        Generate waveforms for a batch of parameters.
        
        Args:
            params: Array of shape (N, 3) with columns [q, s1z, s2z]
            batch_size: Maximum batch size for internal processing (default: 10000)
            
        Returns:
            Complex waveform array of shape (N, 2048)
        """
        n_samples = len(params)
        
        # Convert all parameters
        model_params = np.array([
            self._compute_params(p[0], p[1], p[2]) 
            for p in params
        ], dtype=np.float32)
        
        # Process in batches to avoid memory issues
        if n_samples <= batch_size:
            # Small enough to process in one go
            params_tensor = torch.FloatTensor(model_params).to(self.device)
            amplitude = self.model_ampl(params_tensor).cpu().numpy()
            phase = self.model_phase(params_tensor).cpu().numpy()
        else:
            # Process in chunks
            amplitude = np.empty((n_samples, 2048), dtype=np.float32)
            phase = np.empty((n_samples, 2048), dtype=np.float32)
            
            for start_idx in range(0, n_samples, batch_size):
                end_idx = min(start_idx + batch_size, n_samples)
                batch_params = model_params[start_idx:end_idx]
                params_tensor = torch.FloatTensor(batch_params).to(self.device)
                
                amplitude[start_idx:end_idx] = self.model_ampl(params_tensor).cpu().numpy()
                phase[start_idx:end_idx] = self.model_phase(params_tensor).cpu().numpy()
        
        # Reconstruct complex waveforms
        # Phase is stored as: phase_stored = -1 * unwrap(angle(h)) / norm
        # To get original: h = amp * exp(1j * angle) = amp * exp(-1j * phase_stored * norm)
        waveforms = amplitude * np.exp(-1j * phase * self.norm)
        
        return waveforms
