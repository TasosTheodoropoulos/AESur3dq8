"""
Fine-tune full models on SXS NR data.
Usage:
    python fine_tuning.py --mode "(2,2)" --epochs 3000
    python fine_tuning.py --mode "(2,2)" --epochs 3000 --component ampl
    python fine_tuning.py --mode "(2,2)" --epochs 3000 --component phase
"""
import argparse
import pandas as pd
import os

os.environ["TF_XLA_FLAGS"] = "--tf_xla_auto_jit=0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import warnings
import tensorflow as tf
from newest_models import myoverlap
from newest_utils import (
    get_sxs_hm_data,
    get_phase,
    split_data,
    plot_loss,
    plot_mismatch,
)

warnings.simplefilter("ignore")
tf.get_logger().setLevel("ERROR")

parser = argparse.ArgumentParser()
parser.add_argument("-v", "--verbose",    type=int,   default=2)
parser.add_argument("-e", "--epochs",     type=int,   default=3000)
parser.add_argument("-b", "--batch",      type=int,   default=64)
parser.add_argument("--mode",            type=str,   default="(2,2)")
parser.add_argument("--full-dir",        type=str,   default=None)
parser.add_argument("--outdir",          type=str,   default=None)
parser.add_argument("--lr",              type=float, default=1e-5)
parser.add_argument("--patience",        type=int,   default=300)
parser.add_argument("--component",       type=str,   default="all",
                    choices=["ampl", "phase", "all"],
                    help="Which component to fine-tune: ampl, phase (+ plots), or all")
args = parser.parse_args()

norm = 100
mode_tuple = tuple(int(x) for x in args.mode.strip("()").split(","))
mode_str   = f"{mode_tuple[0]}{mode_tuple[1]}"
full_dir   = args.full_dir or f"full_hm_{mode_str}"
outdir     = args.outdir   or f"fine_hm_{mode_str}"
os.makedirs(outdir, exist_ok=True)

print(f"=== Fine-tuning for mode {mode_tuple} on SXS data ===")

# ── SXS Data ─────────────────────────────────────────────────────────
waves_sxs, params_sxs, names_sxs = get_sxs_hm_data(mode=mode_tuple)
print(f"SXS data: {waves_sxs.shape[0]} waveforms, length {waves_sxs.shape[1]}")

(X_train_phase, X_val_phase, X_test_phase, y_train_phase, y_val_phase, y_test_phase) = split_data(params_sxs, get_phase(waves_sxs))
(X_train_ampl,  X_val_ampl,  X_test_ampl,  y_train_ampl,  y_val_ampl,  y_test_ampl)  = split_data(params_sxs, np.abs(waves_sxs))
print(f"Train={len(X_train_ampl)}, Val={len(X_val_ampl)}, Test={len(X_test_ampl)}")

def make_callbacks(patience):
    return [
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.1, patience=450, min_lr=1e-7),
        # tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=1850, restore_best_weights=True),
    ]

# ── Amplitude fine-tuning ─────────────────────────────────────────────
if args.component in ("ampl", "all"):
    full_model_ampl = tf.keras.models.load_model(os.path.join(full_dir, f"full_model_ampl_{mode_str}.keras"))
    full_model_ampl.optimizer.learning_rate = args.lr
    print(f"Amplitude model loaded from {full_dir}/")

    print(f"\n=== Fine-tuning amplitude model ({args.epochs} epochs) ===")
    hist_ampl = full_model_ampl.fit(
        X_train_ampl, y_train_ampl,
        validation_data=(X_val_ampl, y_val_ampl),
        epochs=args.epochs, batch_size=args.batch,
        verbose=args.verbose, callbacks=make_callbacks(args.patience),
    )
    plot_loss(hist_ampl, os.path.join(outdir, f"fine_ampl_loss_{mode_str}.png"))
    full_model_ampl.save(os.path.join(outdir, f"full_model_ampl_fine_{mode_str}.keras"))
    # Save training history to CSV
    csv_path_ampl = os.path.join(outdir, f"fine_ampl_history_{mode_str}.csv")
    df_ampl = pd.DataFrame(hist_ampl.history)
    df_ampl.insert(0, "epoch", range(1, len(df_ampl) + 1))
    df_ampl.to_csv(csv_path_ampl, index=False)
    print(f"Amplitude history saved to {csv_path_ampl}")
    print(f"Fine-tuned amplitude model saved to {outdir}/")

# ── Phase fine-tuning + plots ─────────────────────────────────────────
if args.component in ("phase", "all"):
    full_model_phase = tf.keras.models.load_model(os.path.join(full_dir, f"full_model_phase_{mode_str}.keras"))
    full_model_phase.optimizer.learning_rate = args.lr
    print(f"Phase model loaded from {full_dir}/")

    print(f"\n=== Fine-tuning phase model ({args.epochs} epochs) ===")
    hist_phase = full_model_phase.fit(
        X_train_phase, y_train_phase,
        validation_data=(X_val_phase, y_val_phase),
        epochs=args.epochs, batch_size=args.batch,
        verbose=args.verbose, callbacks=make_callbacks(args.patience),
    )
    plot_loss(hist_phase, os.path.join(outdir, f"fine_phase_loss_{mode_str}.png"))
    full_model_phase.save(os.path.join(outdir, f"full_model_phase_fine_{mode_str}.keras"))
    # Save training history to CSV
    csv_path_phase = os.path.join(outdir, f"fine_phase_history_{mode_str}.csv")
    df_phase = pd.DataFrame(hist_phase.history)
    df_phase.insert(0, "epoch", range(1, len(df_phase) + 1))
    df_phase.to_csv(csv_path_phase, index=False)
    print(f"Phase history saved to {csv_path_phase}")
    print(f"Fine-tuned phase model saved to {outdir}/")

    # ── Mismatch (requires fine-tuned amplitude model) ────────────────
    ampl_fine_path = os.path.join(outdir, f"full_model_ampl_fine_{mode_str}.keras")
    if args.component == "phase":
        print(f"Loading fine-tuned amplitude model from {ampl_fine_path}")
        full_model_ampl = tf.keras.models.load_model(ampl_fine_path)

    recon = full_model_ampl.predict(X_test_ampl) * np.exp(1j * full_model_phase.predict(X_test_phase) * norm)
    orig  = y_test_ampl * np.exp(1j * y_test_phase * norm)
    mm    = np.array(1 - myoverlap(recon, orig)).flatten()
    print(f"Fine-tuned mismatch — median={np.median(mm):.2e}  mean={np.mean(mm):.2e}  max={np.max(mm):.2e}")

    plot_mismatch(mm, os.path.join(outdir, f"fine_mismatch_{mode_str}.png"))

print(f"DONE — results in {outdir}/")
