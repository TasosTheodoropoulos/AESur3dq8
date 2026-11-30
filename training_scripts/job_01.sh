#!/bin/bash
#
# Full AESur3dq8 training pipeline (AE -> full model -> SXS fine-tune ->
# TorchScript export), with the settings used for the published model:
# neurons_unit=128 (encoder 1024/512/256/128, latent 64, decoder mirror),
# 8192-sample input/output.
#
# Usage (from anywhere):
#   bash training_scripts/job_01.sh                  # 3000 / 3000 / 2000 epochs
#   bash training_scripts/job_01.sh 3000 3000 2000   # ae / full / fine epochs
#   OUT=/path/to/outdir bash training_scripts/job_01.sh
#
# Dataset paths: set AESUR_NRHYBSUR_PATH and AESUR_SXS_PATH (see newest_utils.py).
#
set -e
cd "$(dirname "$0")"

EPOCHS_AE=${1:-3000}
EPOCHS_FULL=${2:-3000}
EPOCHS_FINE=${3:-2000}
MODE="(2,2)"
LATENT=64
NEURONS=128
BATCH_AE=256
BATCH_FULL=256
BATCH_SXS=512
VERBOSITY=2
OUT=${OUT:-outputs}
mkdir -p "$OUT"

echo ">>>>> STEP 1/5: autoencoders"
uv run python ae_train.py --mode "$MODE" -e "$EPOCHS_AE" -b $BATCH_AE -l $LATENT \
    --neurons-unit $NEURONS -v $VERBOSITY --outdir "$OUT"

echo ">>>>> STEP 2/5: full (parameters -> waveform) models"
uv run python full_model_train.py --mode "$MODE" -e "$EPOCHS_FULL" -b $BATCH_FULL -l $LATENT \
    --neurons-full $NEURONS -v $VERBOSITY --ae-dir "$OUT" --outdir "$OUT"

echo ">>>>> STEP 3/5: SXS fine-tuning"
uv run python fine_tuning.py --mode "$MODE" -e "$EPOCHS_FINE" -b $BATCH_SXS -v $VERBOSITY \
    --full-dir "$OUT" --outdir "$OUT"

echo ">>>>> STEP 4/5: export to TorchScript / ONNX"
uv run python convert_to_torch.py --model-dir "$OUT" --out-dir "$OUT/torch" --suffix fine_22

echo ">>>>> STEP 5/5: training-history plot"
uv run python plot_training_history.py --dir "$OUT"

echo ">>>>> DONE — copy $OUT/torch/full_model_{ampl,phase}_fine_22.pth to"
echo "      aesur3dq8/models/full_model_{ampl,phase}_fine.pth to use them in the package."
