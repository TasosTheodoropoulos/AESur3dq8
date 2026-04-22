from optuna.visualization import (
    plot_optimization_history,
    plot_param_importances,
    plot_slice,
    plot_contour,
)
from optuna.integration import TFKerasPruningCallback
import optuna
import argparse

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
from newest_models import myoverlap, get_ae

import matplotlib.pyplot as plt
import numpy as np
import warnings
import tensorflow as tf
import pandas as pd
import os
import gc

warnings.simplefilter("ignore", category=UserWarning)
warnings.simplefilter("ignore", category=Warning)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
# os.environ['XLA_FLAGS'] = '--xla_gpu_enable_command_parallelism=false'
tf.get_logger().setLevel("ERROR")

# For gpu support remember to pip install tensorflow[and-cuda]

# Making the parser
parser = argparse.ArgumentParser(description="Process some integers.")
parser.add_argument("-v", "--verbose", type=int, default=2)
parser.add_argument("-l", "--lat", type=int, default=64)
parser.add_argument("-e", "--epochs", type=int, default=3000)
parser.add_argument("-b", "--batch", type=int, default=1024)
parser.add_argument("-n", "--norm", type=int, default=100)
parser.add_argument("-t", "--trials", type=int, default=20)

args = parser.parse_args()
norm = args.norm
waves_app, params_app, param_keys = get_approximant_data()
print("Approximant data loaded successfully.")
print(
    f"Waves shape: {waves_app.shape}, Params shape: {params_app.shape}, Param keys: {
        param_keys
    }"
)

waves_sxs, params_sxs, names_sxs = get_sxs_data()
print("SXS data loaded successfully.")
print(
    f"Waves shape: {len(waves_sxs)}, Params shape: {len(params_sxs)}, Names: {
        names_sxs[:5]
    }"
)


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

# Make a three subplot figure containing the phase,
# amplitude, and real part of the first wave in the approximant data

plot_initial_data(
    y_train_app_phase[0],
    y_train_app_ampl[0],
    y_train_app_ampl[0] * np.exp(1j * y_train_app_phase[0] * norm),
    path="first_wave_01.png",
)

# ======================================================#
# ==================== OPTUNA===========================#
# ======================================================#
loss_functions = ["mae"]


def objective(trial):
    # Defining the architecture
    latent_dim = trial.suggest_int("latent_dim", 4, 32)
    neurons_unit = trial.suggest_int("neurons_unit", 16, 256)
    activation = trial.suggest_categorical("activation", ["leaky_relu", "tanh"])
    # trial.suggest_categorical("loss_function", ["mae", "mse"])
    loss_functions = "mae"
    regulariser = trial.suggest_float("regulariser", 0.0001, 0.01)
    learning_rate = trial.suggest_float("learning_rate", 0.0001, 0.01)
    # optimizer = trial.suggest_categorical("optimizer", ["Adam", "RMSprop"])
    # Defining the model
    encoder_ampl, decoder_ampl, autoencoder_ampl = get_ae(
        Input_shape=2048,
        latent_dim=latent_dim,
        regulariser=regulariser,
        activ=activation,
        out_activ=activation,
        neurons_unit=neurons_unit,
    )

    encoder_phase, decoder_phase, autoencoder_phase = get_ae(
        Input_shape=2048,
        latent_dim=latent_dim,
        regulariser=regulariser,
        activ=activation,
        out_activ=activation,
        neurons_unit=neurons_unit,
    )

    autoencoder_ampl.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=loss_functions,
        metrics=["mae"],
    )
    autoencoder_phase.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=loss_functions,
        metrics=["mae"],
    )
    # callbacks
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.1,
        patience=125,  # int(N_epochs/5),
        min_lr=0.000001,
        min_delta=0.00001,
    )

    pruning_callback = TFKerasPruningCallback(trial, "val_loss")

    autoencoder_ampl.fit(
        y_train_app_ampl,
        y_train_app_ampl,
        validation_data=(y_val_app_ampl, y_val_app_ampl),
        epochs=args.epochs,
        batch_size=args.batch,
        verbose=args.verbose,
        callbacks=[reduce_lr, pruning_callback],
    )
    autoencoder_phase.fit(
        y_train_app_phase,
        y_train_app_phase,
        validation_data=(y_val_app_phase, y_val_app_phase),
        epochs=args.epochs,
        batch_size=args.batch,
        verbose=args.verbose,
        callbacks=[reduce_lr, pruning_callback],
    )

    # Reconstruction mismatches
    recon_ampl = autoencoder_ampl.predict(y_test_app_ampl)
    recon_phase = autoencoder_phase.predict(y_test_app_phase)
    recon = recon_ampl * np.exp(1j * recon_phase * norm)
    mismatch = 1 - myoverlap(
        recon, y_test_app_ampl * np.exp(1j * y_test_app_phase * norm)
    )

    print(f"Reconstruction mismatch: {mismatch.numpy()}")

    # Save the mismatches and the params in a csv file
    df = pd.DataFrame({"mismatch": mismatch})
    df.to_csv("recon_mismatches.csv", index=False)

    mismatch = mismatch.numpy()
    # Returns a single float
    score = np.mean(mismatch) + np.std(mismatch)

    # 1. Destroy the current TF graph and free GPU VRAM
    tf.keras.backend.clear_session()
    # 2. Force Python to clean up any lingering objects
    gc.collect()

    return float(score)


# Create or load a study using a local sqlite file
study_name = "ae_optimization_study_deep"
storage_name = f"sqlite:///{study_name}.db"

study = optuna.create_study(
    study_name=study_name,
    storage=storage_name,
    direction="minimize",
    load_if_exists=True,  # This is the "Resume" button
)
study.optimize(objective, n_trials=args.trials)

print("Number of finished trials:", len(study.trials))
print("Best trial:", study.best_trial.params)
print("Best score:", study.best_trial.value)

fig1 = plot_optimization_history(study)
fig2 = plot_param_importances(study)
fig3 = plot_slice(study)
fig4 = plot_contour(study)

fig1.write_image("optimization_history_deep.png")
fig2.write_image("param_importances_deep.png")
fig3.write_image("slice_deep.png")
fig4.write_image("contour_deep.png")

best_params = study.best_trial.params
print(best_params)

best_encoder_ampl, best_decoder_ampl, best_model_ampl = get_ae(
    Input_shape=2048,
    latent_dim=best_params["latent_dim"],
    regulariser=best_params["regulariser"],
    activ=best_params["activation"],
    out_activ=best_params["activation"],
    neurons_unit=best_params["neurons_unit"],
)

best_encoder_phase, best_decoder_phase, best_model_phase = get_ae(
    Input_shape=2048,
    latent_dim=best_params["latent_dim"],
    regulariser=best_params["regulariser"],
    activ=best_params["activation"],
    out_activ=best_params["activation"],
    neurons_unit=best_params["neurons_unit"],
)

best_model_ampl.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=best_params["learning_rate"]),
    loss=loss_functions,
    metrics=["mae"],
)
best_model_phase.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=best_params["learning_rate"]),
    loss=loss_functions,
    metrics=["mae"],
)

best_model_ampl.fit(
    y_train_app_ampl,
    y_train_app_ampl,
    validation_data=(y_val_app_ampl, y_val_app_ampl),
    epochs=args.epochs,
    batch_size=args.batch,
    verbose=args.verbose,
)
best_model_phase.fit(
    y_train_app_phase,
    y_train_app_phase,
    validation_data=(y_val_app_phase, y_val_app_phase),
    epochs=args.epochs,
    batch_size=args.batch,
    verbose=args.verbose,
)


recon_ampl = best_model_ampl.predict(y_test_app_ampl)
recon_phase = best_model_phase.predict(y_test_app_phase)
recon = recon_ampl * np.exp(1j * recon_phase * norm)
mismatch = 1 - myoverlap(recon, y_test_app_ampl * np.exp(1j * y_test_app_phase * norm))

print(f"Reconstruction mismatch: {mismatch.numpy()}")

plot_mismatch(mismatch, "mismatch_distribution_deep.png")
plot_initial_data(
    recon[0], recon_ampl[0], recon_phase[0], "reconstructed_waveform_deep.png"
)
