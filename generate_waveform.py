#!/usr/bin/env python
"""
Example script to generate gravitational waveforms with AESur3dq8.

Usage:
    uv run python generate_waveform.py --q 4.0 --s1z 0.5 --s2z -0.3
    uv run python generate_waveform.py --q 2.0 --plot
"""

import argparse
import numpy as np


def main():
    parser = argparse.ArgumentParser(
        description="Generate gravitational waveforms with AESur3dq8"
    )
    parser.add_argument(
        "--q", type=float, default=4.0,
        help="Mass ratio (1 <= q <= 8), default: 4.0"
    )
    parser.add_argument(
        "--s1z", type=float, default=0.0,
        help="Spin of primary BH (-0.8 <= s1z <= 0.8), default: 0.0"
    )
    parser.add_argument(
        "--s2z", type=float, default=0.0,
        help="Spin of secondary BH (-0.8 <= s2z <= 0.8), default: 0.0"
    )
    parser.add_argument(
        "--output", "-o", type=str, default=None,
        help="Output file path (numpy .npy format)"
    )
    parser.add_argument(
        "--plot", action="store_true",
        help="Plot the waveform (requires matplotlib)"
    )
    
    args = parser.parse_args()
    
    from aesur3dq8 import AESur3dq8
    
    # Load model
    print("Loading AESur3dq8 model...")
    model = AESur3dq8()
    
    # Generate waveform
    print(f"\nGenerating waveform:")
    print(f"  Mass ratio q = {args.q}")
    print(f"  Primary spin s1z = {args.s1z}")
    print(f"  Secondary spin s2z = {args.s2z}")
    
    amplitude, phase, waveform = model.generate(
        q=args.q, 
        s1z=args.s1z, 
        s2z=args.s2z,
        return_components=True
    )
    
    print(f"\nWaveform properties:")
    print(f"  Shape: {waveform.shape}")
    print(f"  Max |h|: {np.max(np.abs(waveform)):.6f}")
    print(f"  Duration: {len(waveform) * model.dt:g} M ({len(waveform)} samples, dt = {model.dt} M)")
    
    # Save if requested
    if args.output:
        np.save(args.output, waveform)
        print(f"\nSaved to: {args.output}")
    
    # Plot if requested
    if args.plot:
        try:
            import matplotlib.pyplot as plt
            
            fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
            
            t = model.times  # in units of M, t = 0 at amplitude peak
            
            axes[0].plot(t, amplitude, 'b-', lw=1)
            axes[0].set_ylabel("Amplitude")
            axes[0].set_title(f"AESur3dq8: q={args.q}, s1z={args.s1z}, s2z={args.s2z}")
            axes[0].grid(True, alpha=0.3)
            
            axes[1].plot(t, phase, 'g-', lw=1)
            axes[1].set_ylabel("Phase (rad)")
            axes[1].grid(True, alpha=0.3)
            
            axes[2].plot(t, waveform.real, 'b-', lw=1, label="h₊", alpha=0.8)
            axes[2].plot(t, -waveform.imag, 'r-', lw=1, label="h× = -Im(h)", alpha=0.8)
            axes[2].set_xlabel("Time (M)")
            axes[2].set_ylabel("Strain h")
            axes[2].legend(loc='upper left')
            axes[2].grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig("waveform.png", dpi=150, bbox_inches='tight')
            print("\nPlot saved to: waveform.png")
            plt.show()
            
        except ImportError:
            print("\nInstall matplotlib to plot: uv pip install matplotlib")


if __name__ == "__main__":
    main()
