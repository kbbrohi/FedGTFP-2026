#!/bin/bash


DATASET=LargeST-SD
ROUNDS=100
export CUDA_VISIBLE_DEVICES=${GPU:-0}

# HPC env fix so the GPU is detected.
module unload openmpi 2>/dev/null || true
module unload hpcx 2>/dev/null || true
export LD_PRELOAD=
unset LD_LIBRARY_PATH

cd /opt/data/private/projects
source /opt/data/private/projects/venv/bin/activate
cd paper2/fedgtfp/baselines/
mkdir -p logs


python -u run_baselines.py \
    --models autofed \
    --dataset $DATASET \
    --rounds $ROUNDS \
    --seeds 42 123 456 789 2024 \
    --num_clients 10 \
    --local_epochs 1 \
    --data_device cpu \
    2>&1 | tee logs/5seeds_autofed_${DATASET}.log
