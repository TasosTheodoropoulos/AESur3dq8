"""
Train amplitude + phase autoencoders on higher-mode waveform data.
Usage:
    python ae_train.py --mode "(2,2)" --epochs 3000
    python ae_train.py --mode "(2,2)" --epochs 2 -n 1000   # quick test
"""
import argparse
import os

os.environ["TF_XLA_FLAGS"] = "--tf_xla_auto_jit=0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import warnings
import tensorflow as tf
from newest_models import get_ae, myoverlap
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

# ── CLI ───────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("-v", "--verbose",    type=int,   default=2)
parser.add_argument("-e", "--epochs",     type=int,   default=3000)
parser.add_argument("-n", "--nsamples",   type=int,   default=None)
parser.add_argument("-b", "--batch",      type=int,   default=256)
parser.add_argument("-l", "--lat",        type=int,   default=64)
parser.add_argument("--approximant",      type=str,   default="NRHybSur3dq8")
parser.add_argument("--mode",            type=str,   default="(2,2)")
parser.add_argument("--outdir",          type=str,   default=None)
parser.add_argument("--lr",              type=float, default=1e-4)
parser.add_argument("--patience",        type=int,   default=300)
parser.add_argument("--neurons-unit",    type=int,   default=64)
parser.add_argument("--regulariser",     type=float, default=1e-5)
args = parser.parse_args()

norm = 100
mode_tuple = tuple(int(x) for x in args.mode.strip("()").split(","))
mode_str   = f"{mode_tuple[0]}{mode_tuple[1]}"
outdir     = args.outdir or f"ae_hm_{mode_str}"
os.makedirs(outdir, exist_ok=True)

print(f"=== Training AEs for mode {mode_tuple} ===")
print(f"  latent={args.lat}, neurons={args.neurons_unit}, reg={args.regulariser}, batch={args.batch}")

# ── Data ──────────────────────────────────────────────────────────────
waves, params = get_hm_approximant_data(
    approximant=args.approximant, mode=mode_tuple, N=args.nsamples
)
waves  = np.array(waves)
params = np.array(params)
params[:, 0] = 1.0 / params[:, 0]   # q → 1/q
print(f"Dataset: waves {waves.shape}, params {params.shape}")

phase = get_phase(waves)
ampl  = np.abs(waves)
wf_len = waves.shape[1]

(_, _, _, y_train_phase, y_val_phase, y_test_phase) = split_data(params, phase)
(_, _, _, y_train_ampl,  y_val_ampl,  y_test_ampl)  = split_data(params, ampl)
print(f"Train={len(y_train_ampl)}, Val={len(y_val_ampl)}, Test={len(y_test_ampl)}")

# ── Build AEs ─────────────────────────────────────────────────────────
encoder_ampl,  decoder_ampl,  autoencoder_ampl  = get_ae(
    Input_shape=wf_len, latent_dim=args.lat, regulariser=args.regulariser,
    neurons_unit=args.neurons_unit, activ="leaky_relu", out_activ="linear",
)
encoder_phase, decoder_phase, autoencoder_phase = get_ae(
    Input_shape=wf_len, latent_dim=args.lat, regulariser=args.regulariser,
    neurons_unit=args.neurons_unit, activ="leaky_relu", out_activ="linear",
)

for ae in (autoencoder_ampl, autoencoder_phase):
    ae.compile(optimizer=tf.keras.optimizers.Adam(args.lr), loss="mae", jit_compile=False)

print(f"AE params: {autoencoder_ampl.count_params():,}")

# ── Callbacks helper ──────────────────────────────────────────────────
def make_callbacks(patience):
    return [
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.1, patience=150, min_lr=1e-7),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True),
    ]

# ── Train ─────────────────────────────────────────────────────────────
print(f"\n=== Training amplitude AE ({args.epochs} epochs) ===")
hist_ampl = autoencoder_ampl.fit(
    y_train_ampl, y_train_ampl,
    validation_data=(y_val_ampl, y_val_ampl),
    epochs=args.epochs, batch_size=args.batch,
    verbose=args.verbose, callbacks=make_callbacks(args.patience),
)
plot_loss(hist_ampl, os.path.join(outdir, f"amplitude_ae_loss_{mode_str}.png"))
save_history(hist_ampl, os.path.join(outdir, f"ae_ampl_history_{mode_str}.csv"))

print(f"\n=== Training phase AE ({args.epochs} epochs) ===")
hist_phase = autoencoder_phase.fit(
    y_train_phase, y_train_phase,
    validation_data=(y_val_phase, y_val_phase),
    epochs=args.epochs, batch_size=args.batch,
    verbose=args.verbose, callbacks=make_callbacks(args.patience),
)
plot_loss(hist_phase, os.path.join(outdir, f"phase_ae_loss_{mode_str}.png"))
save_history(hist_phase, os.path.join(outdir, f"ae_phase_history_{mode_str}.csv"))

# ── Save ──────────────────────────────────────────────────────────────
for name, model in [
    (f"autoencoder_ampl_{mode_str}",  autoencoder_ampl),
    (f"encoder_ampl_{mode_str}",      encoder_ampl),
    (f"decoder_ampl_{mode_str}",      decoder_ampl),
    (f"autoencoder_phase_{mode_str}", autoencoder_phase),
    (f"encoder_phase_{mode_str}",     encoder_phase),
    (f"decoder_phase_{mode_str}",     decoder_phase),
]:
    model.save(os.path.join(outdir, f"{name}.keras"))
print(f"Models saved to {outdir}/")

# ── Mismatch ──────────────────────────────────────────────────────────
print(f"\n=== Mismatch on test set ({len(y_test_ampl)} samples) ===")
recon = autoencoder_ampl.predict(y_test_ampl) * np.exp(1j * autoencoder_phase.predict(y_test_phase) * norm)
orig  = y_test_ampl * np.exp(1j * y_test_phase * norm)
mm    = np.array(1 - myoverlap(recon, orig)).flatten()
print(f"  median={np.median(mm):.2e}  mean={np.mean(mm):.2e}  max={np.max(mm):.2e}")

plot_mismatch(mm, os.path.join(outdir, f"mismatch_dist_{mode_str}.png"))
print(f"DONE — results in {outdir}/")
