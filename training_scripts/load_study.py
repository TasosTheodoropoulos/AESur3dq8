import optuna
from newest_models import get_ae

study_name = "ae_optimization_study"
study = optuna.load_study(
    study_name=study_name, storage="sqlite:///ae_optimization_study.db"
)


print("Number of finished trials:", len(study.trials))
print("Best trial:", study.best_trial.params)
print("Best score:", study.best_trial.value)

best_encoder_ampl, best_decoder_ampl, best_model_ampl = get_ae(
    Input_shape=2048,
    latent_dim=study.best_trial.params["latent_dim"],
    regulariser=study.best_trial.params["regulariser"],
    activ=study.best_trial.params["activation"],
    out_activ=study.best_trial.params["activation"],
    neurons_unit=study.best_trial.params["neurons_unit"],
)

best_encoder_phase, best_decoder_phase, best_model_phase = get_ae(
    Input_shape=2048,
    latent_dim=study.best_trial.params["latent_dim"],
    regulariser=study.best_trial.params["regulariser"],
    activ=study.best_trial.params["activation"],
    out_activ=study.best_trial.params["activation"],
    neurons_unit=study.best_trial.params["neurons_unit"],
)

print(best_model_ampl.summary())
print(best_model_phase.summary())
