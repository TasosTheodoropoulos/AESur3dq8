"""
Command-line interface for AESur3dq8.
"""

import argparse
import numpy as np


def main():
    parser = argparse.ArgumentParser(
        description="Generate gravitational waveforms with AESur3dq8"
    )
    parser.add_argument(
        "--q", type=float, required=True,
        help="Mass ratio (1 <= q <= 8)"
    )
    parser.add_argument(
        "--s1z", type=float, default=0.0,
        help="Spin of primary BH along angular momentum (-0.8 <= s1z <= 0.8)"
    )
    parser.add_argument(
        "--s2z", type=float, default=0.0,
        help="Spin of secondary BH along angular momentum (-0.8 <= s2z <= 0.8)"
    )
    parser.add_argument(
        "--output", "-o", type=str, default=None,
        help="Output file path (numpy .npy format)"
    )
    parser.add_argument(
        "--plot", action="store_true",
        help="Plot the waveform"
    )
    parser.add_argument(
        "--device", type=str, default="cpu",
        choices=["cpu", "cuda"],
        help="Device to run inference on"
    )
    
    args = parser.parse_args()
    
    from aesur3dq8 import AESur3dq8
    
    # Load model and generate waveform
    print(f"Generating waveform for q={args.q}, s1z={args.s1z}, s2z={args.s2z}")
    model = AESur3dq8(device=args.device)
    amplitude, phase, waveform = model.generate(
        q=args.q, s1z=args.s1z, s2z=args.s2z,
        return_components=True
    )
    
    print(f"Waveform shape: {waveform.shape}")
    print(f"Max amplitude: {np.max(np.abs(waveform)):.6f}")
    
    # Save if requested
    if args.output:
        np.save(args.output, waveform)
        print(f"Waveform saved to {args.output}")
    
    # Plot if requested
    if args.plot:
        try:
            import matplotlib.pyplot as plt
            
            fig, axes = plt.subplots(3, 1, figsize=(12, 8))
            
            t = model.times  # in units of M, t = 0 at amplitude peak
            
            axes[0].plot(t, amplitude)
            axes[0].set_ylabel("Amplitude")
            axes[0].set_title(f"AESur3dq8: q={args.q}, s1z={args.s1z}, s2z={args.s2z}")
            
            axes[1].plot(t, phase)
            axes[1].set_ylabel("Phase (rad)")
            
            axes[2].plot(t, waveform.real, label=r"$h_+$ = Re")
            axes[2].plot(t, -waveform.imag, label=r"$h_\times$ = -Im", alpha=0.7)
            axes[2].set_xlabel("Time (M)")
            axes[2].set_ylabel("Strain")
            axes[2].legend()
            
            plt.tight_layout()
            plt.show()
            
        except ImportError:
            print("matplotlib not installed. Install with: uv pip install matplotlib")


if __name__ == "__main__":
    main()
