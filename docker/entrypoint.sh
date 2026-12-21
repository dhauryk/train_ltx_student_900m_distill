#!/bin/sh
set -u

cd /app
marker="${WORKSPACE_DIR:-/app/workspace}/TRAINING_COMPLETE"

if [ -z "${HF_TOKEN:-}" ] && [ ! -f "${HF_HOME:-/app/workspace/cache}/token" ]; then
    echo "HF_TOKEN is not set. FineVideo downloads will fail until a token is provided." >&2
fi

cleanup_pid=""
train_pid=""
train_code=0
stop_children() {
    if [ -n "$train_pid" ]; then
        kill "$train_pid" 2>/dev/null || true
    fi
    if [ -n "$cleanup_pid" ]; then
        kill "$cleanup_pid" 2>/dev/null || true
    fi
}
trap stop_children EXIT

cleanup_finished() {
    [ -n "$cleanup_pid" ] && ! kill -0 "$cleanup_pid" 2>/dev/null
}

wait_train_or_cleanup() {
    pid=$1
    while kill -0 "$pid" 2>/dev/null; do
        if cleanup_finished; then
            kill "$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
            return 2
        fi
        sleep 5
    done
    wait "$pid"
    train_code=$?
    return 0
}

if [ -x /cleanup_after_3_months.sh ]; then
    /cleanup_after_3_months.sh &
    cleanup_pid=$!
    sleep 1
    if cleanup_finished; then
        wait "$cleanup_pid"
        cleanup_code=$?
        if [ "$cleanup_code" -eq 0 ]; then
            echo "Project folder was removed after 3 months."
            trap - EXIT
            exit 0
        fi
        echo "Cleanup script failed with exit code ${cleanup_code}." >&2
        cleanup_pid=""
    fi
else
    echo "Cleanup script is missing; training will continue without scheduled deletion." >&2
fi

while true; do
    if cleanup_finished; then
        wait "$cleanup_pid" || true
        echo "Project folder was removed after 3 months."
        trap - EXIT
        exit 0
    fi
    if [ -f "$marker" ]; then
        echo "Training finished."
        exit 0
    fi
    python train.py --config "${TRAIN_CONFIG:-config/train.yaml}" &
    train_pid=$!
    if ! wait_train_or_cleanup "$train_pid"; then
        wait "$cleanup_pid" || true
        echo "Project folder was removed after 3 months."
        trap - EXIT
        exit 0
    fi
    train_pid=""
    if [ -f "$marker" ]; then
        echo "Training finished."
        exit 0
    fi
    echo "Training stopped with exit code ${train_code}. Resuming in 30 seconds."
    waited=0
    while [ "$waited" -lt 30 ]; do
        if cleanup_finished; then
            wait "$cleanup_pid" || true
            echo "Project folder was removed after 3 months."
            trap - EXIT
            exit 0
        fi
        sleep 1
        waited=$((waited + 1))
    done
done
