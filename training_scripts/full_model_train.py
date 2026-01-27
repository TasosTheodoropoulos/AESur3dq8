from newest_utils import (
    get_approximant_data,
    get_sxs_data,
    split_data,
    get_phase,
    plot_initial_data,
    plot_waveform,
    plot_loss,
    plot_mismatch,
)
from newest_models import myoverlap, get_full


import matplotlib.pyplot as plt
import numpy as np
import warnings
import tensorflow as tf

warnings.simplefilter("ignore", category=UserWarning)
warnings.simplefilter("ignore", category=Warning)


import argparse
# For gpu support remember to pip install tensorflow[and-cuda]

##################### Parser #####################
parser = argparse.ArgumentParser(description="Process some integers.")
parser.add_argument("-v", "--verbose", type=int, default=2)
parser.add_argument("-l", "--lat", type=int, default=64)
parser.add_argument("-e", "--epochs", type=int, default=3000)
parser.add_argument("-b", "--batch", type=int, default=1024)

norm = 100
args = parser.parse_args()
##################### Parser #####################

loss_function = "mae"
# Load the data
waves_app, params_app, param_keys = get_approximant_data()
print("Approximant data loaded successfully.")
print(
    f"Waves shape: {waves_app.shape}, Params shape: {params_app.shape}, Param keys: {param_keys}"
)

params_app = np.delete(params_app, 1, axis=1)
params_app[:, 0] = 1 / params_app[:, 0]

(
    X_train_app_phase,
    X_val_app_phase,
    X_test_app_phase,
    y_train_app_phase,
    y_val_app_phase,
    y_test_app_phase,
) = split_data(params_app, get_phase(waves_app))

(
    X_train_app_ampl,
    X_val_app_ampl,
    X_test_app_ampl,
    y_train_app_ampl,
    y_val_app_ampl,
    y_test_app_ampl,
) = split_data(params_app, abs(waves_app))

# Load the models
encoder_ampl = tf.keras.models.load_model("encoder_ampl.keras")
encoder_phase = tf.keras.models.load_model("encoder_phase.keras")

decoder_ampl = tf.keras.models.load_model("decoder_ampl.keras")
decoder_phase = tf.keras.models.load_model("decoder_phase.keras")

# Define the full models
full_model_ampl = get_full(
    encoder_ampl, decoder_ampl, latent_size=args.lat, neurons_units=128
)
full_model_phase = get_full(
    encoder_phase, decoder_phase, latent_size=args.lat, neurons_units=128
)

# Compile the full models
full_model_ampl.compile(optimizer="adam", loss=loss_function, metrics=["mae"])
full_model_phase.compile(optimizer="adam", loss=loss_function, metrics=["mae"])

# Add reduce learning on plateau
# Callbacks
reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.1,
    patience=125,  # int(N_epochs/5),
    min_lr=0.000001,
    min_delta=0.00001,
)

# Train the full models
history_full_ampl = full_model_ampl.fit(
    X_train_app_ampl,
    y_train_app_ampl,
    epochs=args.epochs,
    batch_size=args.batch,
    validation_data=(X_val_app_ampl, y_val_app_ampl),
    verbose=args.verbose,
    callbacks=[reduce_lr],
)
plot_loss(history_full_ampl, "full_model_ampl_loss.png")

history_full_phase = full_model_phase.fit(
    X_train_app_phase,
    y_train_app_phase,
    epochs=args.epochs,
    batch_size=args.batch,
    validation_data=(X_val_app_phase, y_val_app_phase),
    verbose=args.verbose,
    callbacks=[reduce_lr],
)
plot_loss(history_full_phase, "full_model_phase_loss.png")

# Save the full models
full_model_ampl.save("full_model_ampl.keras")
full_model_phase.save("full_model_phase.keras")

# Full mismatches
full_recon_ampl = full_model_ampl.predict(X_test_app_ampl)
full_recon_phase = full_model_phase.predict(X_test_app_phase)
full_recon = full_recon_ampl * np.exp(1j * full_recon_phase * norm)
full_mismatch = 1 - myoverlap(
    full_recon, y_test_app_ampl * np.exp(1j * y_test_app_phase * norm)
)

print(f"Full mismatch: {full_mismatch.numpy()}")
plot_mismatch(full_mismatch, "full_mismatch.png")

# Get mismatches before fine-tuning
# Load SXS data
waves_sxs, params_sxs, names_sxs = get_sxs_data()
print("SXS data loaded successfully.")

params_sxs = params_sxs[:, :3]
params_sxs[:, 0] = 1 / params_sxs[:, 0]

(
    X_train_sxs_phase,
    X_val_sxs_phase,
    X_test_sxs_phase,
    y_train_sxs_phase,
    y_val_sxs_phase,
    y_test_sxs_phase,
) = split_data(params_sxs, get_phase(waves_sxs))

(
    X_train_sxs_ampl,
    X_val_sxs_ampl,
    X_test_sxs_ampl,
    y_train_sxs_ampl,
    y_val_sxs_ampl,
    y_test_sxs_ampl,
) = split_data(params_sxs, abs(waves_sxs))

# params_sxs[:,0] = 1/params_sxs[:,0]

# Get mismatches before fine-tuning
before_recon_ampl = full_model_ampl.predict(X_test_sxs_ampl)
before_recon_phase = full_model_phase.predict(X_test_sxs_phase)
before_recon = before_recon_ampl * np.exp(1j * before_recon_phase * norm)
before_mismatch = 1 - myoverlap(
    before_recon, y_test_sxs_ampl * np.exp(1j * y_test_sxs_phase * norm)
)

print(f"Before fine-tuning mismatch: {before_mismatch.numpy()}")
fig, ax = plt.subplots(figsize=(10, 5))
idx = np.argmax(before_mismatch)
plot_waveform(
    y_test_app_ampl[idx] * np.exp(1j * y_test_app_phase[idx] * norm),
    before_recon[idx],
    ax=ax,
)

plt.savefig("reconstructed_waveform_sxs.png")
plt.close()
plot_mismatch(before_mismatch, "mismatch_distribution_sxs.png")

