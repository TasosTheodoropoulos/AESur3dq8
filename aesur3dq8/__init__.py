"""
AESur3dq8: Fast neural network surrogate for gravitational waveforms.
"""

from importlib.metadata import PackageNotFoundError, version

from .model import AESur3dq8

try:
    __version__ = version("aesur3dq8")
except PackageNotFoundError:  # running from a source checkout without install
    __version__ = "unknown"

__all__ = ["AESur3dq8"]
