"""
Plot the three-stage training-loss figure (autoencoder -> full model -> SXS
fine-tuning) for amplitude and phase, with the learning-rate schedule on a
secondary axis, from the history CSVs written by the training scripts:

    ae_{ampl,phase}_history_22.csv      (ae_train.py)
    full_{ampl,phase}_history_22.csv    (full_model_train.py)
    fine_{ampl,phase}_history_22.csv    (fine_tuning.py)

Usage:
    uv run python plot_training_history.py --dir outputs
    uv run python plot_training_history.py --dir outputs --smooth 50
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="outputs", help="directory with the history CSVs")
ap.add_argument("--suffix", default="22", help="mode suffix of the CSV names")
ap.add_argument("--smooth", type=int, default=1, help="moving-average window (epochs)")
ap.add_argument("-o", "--output", default=None, help="output PDF (default: <dir>/training_stages.pdf)")
args = ap.parse_args()


def load(stage, comp):
    df = pd.read_csv(os.path.join(args.dir, f"{stage}_{comp}_history_{args.suffix}.csv"))
    lr_col = "learning_rate" if "learning_rate" in df.columns else "lr"
    out = {"loss": df["loss"].to_numpy(), "val_loss": df["val_loss"].to_numpy(),
           "lr": df[lr_col].to_numpy()}
    if args.smooth > 1:
        for k in ("loss", "val_loss"):
            out[k] = pd.Series(out[k]).rolling(args.smooth, min_periods=1).mean().to_numpy()
    return out


stages = [
    ("#1f77b4", "Stage 1:\nAutoencoder\n(NRHybSur3dq8)", load("ae", "ampl"), load("ae", "phase")),
    ("#ff7f0e", "Stage 2:\nFull Model\n(NRHybSur3dq8)", load("full", "ampl"), load("full", "phase")),
    ("#2ca02c", "Stage 3:\nFine-tuning\n(SXS Catalog)", load("fine", "ampl"), load("fine", "phase")),
]
widths = [len(s[2]["loss"]) for s in stages]
offsets = np.concatenate([[0], np.cumsum(widths)])

fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True,
                         gridspec_kw={"width_ratios": widths, "wspace": 0.0})

lr_axes = []
for i, (ax, (color, label, A, P)) in enumerate(zip(axes, stages)):
    x = offsets[i] + np.arange(1, len(A["loss"]) + 1)
    xp = offsets[i] + np.arange(1, len(P["loss"]) + 1)
    # Amplitude = solid, phase = dashed; training = faint, validation = bold.
    ax.semilogy(x, A["loss"], color=color, lw=0.8, alpha=0.35)
    ax.semilogy(x, A["val_loss"], color=color, lw=1.6)
    ax.semilogy(xp, P["loss"], color=color, lw=0.8, alpha=0.35, ls="--")
    ax.semilogy(xp, P["val_loss"], color=color, lw=1.6, ls="--")

    axr = ax.twinx()
    axr.semilogy(x, A["lr"], color="0.5", lw=1.2, alpha=0.7)
    axr.set_ylim(5e-8, 3e-4)
    lr_axes.append(axr)

    ax.set_xlim(offsets[i], offsets[i + 1])
    step = 1000 if widths[i] >= 1500 else max(100, widths[i] // 3 // 100 * 100)
    ticks = np.arange(offsets[i], offsets[i + 1] + 1, step)
    ax.set_xticks(ticks if i == 0 else ticks[1:])
    ax.text(0.5, 0.62, label, transform=ax.transAxes, color=color,
            ha="center", va="center", fontsize=12, fontweight="bold")

axes[0].set_ylim(8e-6, 1.5e-1)
axes[0].set_ylabel("Loss (MAE)")
for axr in lr_axes[:-1]:
    axr.set_yticklabels([])
lr_axes[-1].set_ylabel("Learning Rate", color="0.4")
fig.supxlabel("Epoch (cumulative across stages)", y=0.02)

handles = [
    Line2D([0], [0], color="0.2", lw=1.6, label="Validation"),
    Line2D([0], [0], color="0.2", lw=0.8, alpha=0.5, label="Training"),
    Line2D([0], [0], color="0.2", lw=1.4, ls="-", label="Amplitude"),
    Line2D([0], [0], color="0.2", lw=1.4, ls="--", label="Phase"),
    Line2D([0], [0], color="0.5", lw=1.2, label="Learning Rate"),
]
axes[-1].legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.9)

plt.tight_layout(rect=[0, 0.03, 1, 1])
out = args.output or os.path.join(args.dir, "training_stages.pdf")
plt.savefig(out, bbox_inches="tight", dpi=300)
plt.savefig(os.path.splitext(out)[0] + ".png", bbox_inches="tight", dpi=150)
print(f"Saved {out} (+ .png)")
