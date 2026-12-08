#!/bin/sh
set -u

cd /app
marker="${WORKSPACE_DIR:-/app/workspace}/TRAINING_COMPLETE"

if [ -z "${HF_TOKEN:-}" ] && [ ! -f "${HF_HOME:-/app/workspace/cache}/token" ]; then
    echo "HF_TOKEN is not set. FineVideo downloads will fail until a token is provided." >&2
fi

while true; do
    if [ -f "$marker" ]; then
        echo "Training finished."
        exit 0
    fi
    python train.py --config "${TRAIN_CONFIG:-config/train.yaml}"
    code=$?
    if [ -f "$marker" ]; then
        echo "Training finished."
        exit 0
    fi
    echo "Training stopped with exit code ${code}. Resuming in 30 seconds."
    sleep 30
done
