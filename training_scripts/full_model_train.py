"""
Train the full model (params → waveform) using pre-trained AE weights.
Usage:
    python full_model_train.py --mode "(2,2)" --epochs 3000
"""
import argparse
import os

os.environ["TF_XLA_FLAGS"] = "--tf_xla_auto_jit=0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import warnings
import tensorflow as tf
from newest_models import myoverlap, get_full
from newest_utils import (
    get_hm_approximant_data,
    get_phase,
    split_data,
    plot_loss,
    save_history,
    plot_mismatch,
)

warnings.simplefilter("ignore")
tf.get_logger().setLevel("ERROR")

parser = argparse.ArgumentParser()
parser.add_argument("-v", "--verbose",    type=int,   default=2)
parser.add_argument("-e", "--epochs",     type=int,   default=3000)
parser.add_argument("-n", "--nsamples",   type=int,   default=None)
parser.add_argument("-b", "--batch",      type=int,   default=256)
parser.add_argument("-l", "--lat",        type=int,   default=64)
parser.add_argument("--approximant",      type=str,   default="NRHybSur3dq8")
parser.add_argument("--mode",            type=str,   default="(2,2)")
parser.add_argument("--ae-dir",          type=str,   default=None)
parser.add_argument("--outdir",          type=str,   default=None)
parser.add_argument("--lr",              type=float, default=1e-4)
parser.add_argument("--patience",        type=int,   default=300)
parser.add_argument("--neurons-full",    type=int,   default=128)
args = parser.parse_args()

norm = 100
mode_tuple = tuple(int(x) for x in args.mode.strip("()").split(","))
mode_str   = f"{mode_tuple[0]}{mode_tuple[1]}"
ae_dir     = args.ae_dir or f"ae_hm_{mode_str}"
outdir     = args.outdir or f"full_hm_{mode_str}"
os.makedirs(outdir, exist_ok=True)

print(f"=== Training full models for mode {mode_tuple} ===")
print(f"  AE dir: {ae_dir}, output: {outdir}")

# ── Data ──────────────────────────────────────────────────────────────
waves, params = get_hm_approximant_data(
    approximant=args.approximant, mode=mode_tuple, N=args.nsamples
)
waves  = np.array(waves)
params = np.array(params)
params[:, 0] = 1.0 / params[:, 0]

(X_train_phase, X_val_phase, X_test_phase, y_train_phase, y_val_phase, y_test_phase) = split_data(params, get_phase(waves))
(X_train_ampl,  X_val_ampl,  X_test_ampl,  y_train_ampl,  y_val_ampl,  y_test_ampl)  = split_data(params, np.abs(waves))
print(f"Train={len(X_train_ampl)}, Val={len(X_val_ampl)}, Test={len(X_test_ampl)}")

# ── Load AE weights ──────────────────────────────────────────────────
encoder_ampl  = tf.keras.models.load_model(os.path.join(ae_dir, f"encoder_ampl_{mode_str}.keras"))
encoder_phase = tf.keras.models.load_model(os.path.join(ae_dir, f"encoder_phase_{mode_str}.keras"))
decoder_ampl  = tf.keras.models.load_model(os.path.join(ae_dir, f"decoder_ampl_{mode_str}.keras"))
decoder_phase = tf.keras.models.load_model(os.path.join(ae_dir, f"decoder_phase_{mode_str}.keras"))
print("AE models loaded.")

# ── Build full models ─────────────────────────────────────────────────
full_model_ampl = get_full(encoder_ampl, decoder_ampl, latent_size=args.lat, neurons_units=args.neurons_full)
full_model_phase = get_full(encoder_phase, decoder_phase, latent_size=args.lat, neurons_units=args.neurons_full)

for fm in (full_model_ampl, full_model_phase):
    fm.compile(optimizer=tf.keras.optimizers.Adam(args.lr), loss="mae", jit_compile=False)

def make_callbacks(patience):
    return [
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.1, patience=150, min_lr=1e-7),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
    ]

# ── Train ─────────────────────────────────────────────────────────────
print(f"\n=== Training full amplitude model ({args.epochs} epochs) ===")
hist_ampl = full_model_ampl.fit(
    X_train_ampl, y_train_ampl,
    validation_data=(X_val_ampl, y_val_ampl),
    epochs=args.epochs, batch_size=args.batch,
    verbose=args.verbose, callbacks=make_callbacks(args.patience),
)
plot_loss(hist_ampl, os.path.join(outdir, f"full_ampl_loss_{mode_str}.png"))
save_history(hist_ampl, os.path.join(outdir, f"full_ampl_history_{mode_str}.csv"))

print(f"\n=== Training full phase model ({args.epochs} epochs) ===")
hist_phase = full_model_phase.fit(
    X_train_phase, y_train_phase,
    validation_data=(X_val_phase, y_val_phase),
    epochs=args.epochs, batch_size=args.batch,
    verbose=args.verbose, callbacks=make_callbacks(args.patience),
)
plot_loss(hist_phase, os.path.join(outdir, f"full_phase_loss_{mode_str}.png"))
save_history(hist_phase, os.path.join(outdir, f"full_phase_history_{mode_str}.csv"))

# ── Save ──────────────────────────────────────────────────────────────
full_model_ampl.save(os.path.join(outdir, f"full_model_ampl_{mode_str}.keras"))
full_model_phase.save(os.path.join(outdir, f"full_model_phase_{mode_str}.keras"))
print(f"Full models saved to {outdir}/")

# ── Mismatch ──────────────────────────────────────────────────────────
recon = full_model_ampl.predict(X_test_ampl) * np.exp(1j * full_model_phase.predict(X_test_phase) * norm)
orig  = y_test_ampl * np.exp(1j * y_test_phase * norm)
mm    = np.array(1 - myoverlap(recon, orig)).flatten()
print(f"Full model mismatch — median={np.median(mm):.2e}  mean={np.mean(mm):.2e}  max={np.max(mm):.2e}")

plot_mismatch(mm, os.path.join(outdir, f"full_mismatch_{mode_str}.png"))
print(f"DONE — results in {outdir}/")
