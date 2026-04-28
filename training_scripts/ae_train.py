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
from newest_models import myoverlap, loss_function, get_ae, get_full


import matplotlib.pyplot as plt
import numpy as np
import warnings
import tensorflow as tf
import pandas as pd
import os

warnings.simplefilter("ignore", category=UserWarning)
warnings.simplefilter("ignore", category=Warning)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
tf.get_logger().setLevel("ERROR")

import argparse
# For gpu support remember to pip install tensorflow[and-cuda]

# Making the parser
parser = argparse.ArgumentParser(description="Process some integers.")
parser.add_argument("-v", "--verbose", type=int, default=2)
parser.add_argument("-l", "--lat", type=int, default=64)
parser.add_argument("-e", "--epochs", type=int, default=3000)
parser.add_argument("-b", "--batch", type=int, default=1024)

norm = 100
args = parser.parse_args()
waves_app, params_app, param_keys = get_approximant_data()
print("Approximant data loaded successfully.")
print(
    f"Waves shape: {waves_app.shape}, Params shape: {params_app.shape}, Param keys: {param_keys}"
)

waves_sxs, params_sxs, names_sxs = get_sxs_data()
print("SXS data loaded successfully.")
print(
    f"Waves shape: {len(waves_sxs)}, Params shape: {len(params_sxs)}, Names: {names_sxs[:5]}"
)  # Display first 5 names

# Problem with the params
# Changing them properly here

params_app = np.delete(params_app, 1, axis=1)
params_sxs = params_sxs[:, :3]

params_app[:, 0] = 1 / params_app[:, 0]
params_sxs[:, 0] = 1 / params_sxs[:, 0]
(
    X_train_app_phase,
    X_val_app_phase,
    X_test_app_phase,
    y_train_app_phase,
    y_val_app_phase,
    y_test_app_phase,
) = split_data(params_app, get_phase(waves_app))
(
    X_train_sxs_phase,
    X_val_sxs_phase,
    X_test_sxs_phase,
    y_train_sxs_phase,
    y_val_sxs_phase,
    y_test_sxs_phase,
) = split_data(params_sxs, get_phase(waves_sxs))
(
    X_train_app_ampl,
    X_val_app_ampl,
    X_test_app_ampl,
    y_train_app_ampl,
    y_val_app_ampl,
    y_test_app_ampl,
) = split_data(params_app, abs(waves_app))
(
    X_train_sxs_ampl,
    X_val_sxs_ampl,
    X_test_sxs_ampl,
    y_train_sxs_ampl,
    y_val_sxs_ampl,
    y_test_sxs_ampl,
) = split_data(params_sxs, abs(waves_sxs))

print(params_app[0], params_sxs[0])
print(len(X_test_sxs_ampl), len(X_test_app_ampl))
# Make a three subplot figure containing the phase, amplitude, and real part of the first wave in the approximant data
plot_initial_data(
    y_train_app_phase[0],
    y_train_app_ampl[0],
    y_train_app_ampl[0] * np.exp(1j * y_train_app_phase[0] * norm),
    path="first_wave_01.png",
)

encoder_ampl, decoder_ampl, autoencoder_ampl = get_ae(
    Input_shape=2048, latent_dim=args.lat, regulariser=0.001
)
print(encoder_ampl.summary())

encoder_phase, decoder_phase, autoencoder_phase = get_ae(
    Input_shape=2048, latent_dim=args.lat, regulariser=0.001
)
print(encoder_phase.summary())
loss_function = "mae"  # loss_function

l_rate = 0.0001
autoencoder_ampl.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=l_rate),
    loss=loss_function,
    metrics=["mae"],
)
autoencoder_phase.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=l_rate),
    loss=loss_function,
    metrics=["mae"],
)

# Callbacks
reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.1,
    patience=125,  # int(N_epochs/5),
    min_lr=0.000001,
    min_delta=0.00001,
)

# First training of the autoencoder for the amplitude with Approximant data
history_autoencoder_ampl = autoencoder_ampl.fit(
    y_train_app_ampl,
    y_train_app_ampl,
    validation_data=(y_val_app_ampl, y_val_app_ampl),
    epochs=args.epochs,
    batch_size=args.batch,
    verbose=args.verbose,
    callbacks=[reduce_lr],
)

plot_loss(history_autoencoder_ampl, "amplitude_autoencoder_loss.png")

# First training of the autoencoder for the phase with Approximant data
history_autoencoder_phase = autoencoder_phase.fit(
    y_train_app_phase,
    y_train_app_phase,
    validation_data=(y_val_app_phase, y_val_app_phase),
    epochs=args.epochs,
    batch_size=args.batch,
    verbose=args.verbose,
    callbacks=[reduce_lr],
)

plot_loss(history_autoencoder_phase, "phase_autoencoder_loss.png")

# Reconstruction mismatches
recon_ampl = autoencoder_ampl.predict(y_test_app_ampl)
recon_phase = autoencoder_phase.predict(y_test_app_phase)
recon = recon_ampl * np.exp(1j * recon_phase * norm)
mismatch = 1 - myoverlap(recon, y_test_app_ampl * np.exp(1j * y_test_app_phase * norm))

print(f"Reconstruction mismatch: {mismatch.numpy()}")
# Plot the first reconstructed waveform
fig, ax = plt.subplots(figsize=(10, 5))
idx = np.argmax(mismatch)
plot_waveform(
    y_test_app_ampl[idx] * np.exp(1j * y_test_app_phase[idx] * norm), recon[idx], ax=ax
)

plt.savefig("reconstructed_waveform.png")
plt.close()


# Save the mismatches and the params in a csv file
df = pd.DataFrame({"mismatch": mismatch})
df.to_csv("recon_mismatches.csv", index=False)

plot_mismatch(mismatch, "mismatch_distribution.png")

# Save the models
autoencoder_ampl.save("autoencoder_ampl.keras")
autoencoder_phase.save("autoencoder_phase.keras")

encoder_ampl.save("encoder_ampl.keras")
encoder_phase.save("encoder_phase.keras")

decoder_ampl.save("decoder_ampl.keras")
decoder_phase.save("decoder_phase.keras")
