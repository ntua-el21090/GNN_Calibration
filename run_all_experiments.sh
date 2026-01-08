#!/bin/bash

CONFIG_PATH="configs/training.txt"
SCRIPT_PATH="scripts/training.py"

DATASETS=("ENZYMES")
MODELS=("gat")
SEEDS=(1 2 40 42)

for DATASET in "${DATASETS[@]}"; do
  for MODEL in "${MODELS[@]}"; do
    for SEED in "${SEEDS[@]}"; do

      echo "=============================================="
      echo "Running experiment:"
      echo "  Dataset: $DATASET"
      echo "  Model:   $MODEL"
      echo "  Seed:    $SEED"
      echo "=============================================="

      cat > $CONFIG_PATH <<EOF
{
    "dataset_name": "$DATASET",
    "model_name": "$MODEL",
    "hidden_channels": 64,
    "num_layers": 3,
    "dropout": 0.5,
    "batch_size": 64,
    "lr": 0.001,
    "weight_decay": 0.0005,
    "max_epochs": 300,
    "early_stopping_patience": 100,
    "device": "cpu",
    "seed": $SEED
}
EOF

      python $SCRIPT_PATH

    done
  done
done