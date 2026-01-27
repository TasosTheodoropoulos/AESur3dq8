#!/bin/bash
echo ">>>>> ACTIVATE uv virtual environment"


#uv run main.py -v 2 -l 64 -e 4501 -p 400 -b 1024 -tr 0.5 -loss 'custom'
epochs=3500
batch_size=128
latent_size=64
batch_size_sxs=64
uv run ae_train.py -v 2 -l $latent_size -e $epochs  -b $batch_size 

uv run full_model_train.py -v 2 -l $latent_size -e $epochs  -b $batch_size 

uv run fine_tuning.py -v 2 -l $latent_size -e $epochs  -b $batch_size_sxs 

echo ">>>>> DONE"
