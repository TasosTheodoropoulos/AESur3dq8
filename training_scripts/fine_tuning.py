from newest_utils import (
                get_sxs_data,
                    split_data,
                        get_phase,
                            plot_initial_data,
                                plot_waveform,
                                plot_loss,
                                plot_mismatch,
                                )

from newest_models import myoverlap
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
# Load SXS data
waves_sxs, params_sxs, names_sxs = get_sxs_data()
print("SXS data loaded successfully.")

params_sxs = params_sxs[:, :3]
params_sxs[:,0] = 1/params_sxs[:,0]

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


# Load the models

full_model_ampl= tf.keras.models.load_model("full_model_ampl.keras")
full_model_phase = tf.keras.models.load_model("full_model_phase.keras")

# Fine tuning
# Change the value of the learning rate before restarting training
full_model_ampl.optimizer.learning_rate = 0.00001
full_model_phase .optimizer.learning_rate = 0.00001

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
            X_train_sxs_ampl,
                y_train_sxs_ampl,
                    epochs=args.epochs,
                        batch_size=args.batch,
                            validation_data=(X_val_sxs_ampl, y_val_sxs_ampl),
                                verbose=args.verbose,
                                    callbacks=[reduce_lr],
                                    )
plot_loss(history_full_ampl, "full_model_ampl_fine_loss.png")

history_full_phase = full_model_phase.fit(
            X_train_sxs_phase,
                y_train_sxs_phase,
                    epochs=args.epochs,
                        batch_size=args.batch,
                            validation_data=(X_val_sxs_phase, y_val_sxs_phase),
                                verbose=args.verbose,
                                    callbacks=[reduce_lr],
                                    )
plot_loss(history_full_phase, "full_model_phase_fine_loss.png")


# Save the fine-tuned models

full_model_ampl.save("full_model_ampl_fine.keras")
full_model_phase.save("full_model_phase_fine.keras")

# Get the mismatches after fine-tuning

after_recon_ampl = full_model_ampl.predict(X_test_sxs_ampl)
after_recon_phase = full_model_phase.predict(X_test_sxs_phase)
after_recon = after_recon_ampl * np.exp(1j * after_recon_phase * norm)
after_mismatch = 1 - myoverlap(
            after_recon, y_test_sxs_ampl * np.exp(1j * y_test_sxs_phase * norm)
            )

print(f"Before fine-tuning mismatch: {after_mismatch.numpy()}")
fig, ax = plt.subplots(figsize=(10, 5))
idx = np.argmax(after_mismatch)
plot_waveform(
                    y_test_sxs_ampl[idx] * np.exp(1j * y_test_sxs_phase[idx] * norm), after_recon[idx], ax=ax
                                )

plt.savefig("reconstructed_waveform_fine.png")
plt.close()

plot_mismatch(after_mismatch, "mismatch_distribution_fine.png")
