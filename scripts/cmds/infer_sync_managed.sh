#!/usr/bin/env bash
# Managed sync rollout:
#   1. Start a policy server from a checkpoint.
#   2. Start AIRBOT sync inference with MCAP recording.
#   3. Periodically upload saved .mcap files to a remote server.
#   4. Watch the checkpoint directory and restart rollout after stable updates.
#
# This wrapper is intentionally independent from serve_policy.sh and infer_sync.sh
# so existing commands keep their current behavior.
set -euo pipefail

cd "$(dirname "$0")/../.."
REPO_ROOT="$(pwd)"

# --- POLICY SERVER CONFIG ------------------------------------------------------
POLICY_CONFIG=pi06_rl_pretrain_airbot_clothes_folding
CHECKPOINT_DIR=checkpoints/pi06_rl_pretrain_airbot_clothes_folding/policy_iter0/XXXXX
CHECKPOINT_WATCH_DIR="${CHECKPOINT_DIR}"
PORT=8000
TMP_ROOT=./.tmp/managed_infer_sync

# --- INFERENCE CONFIG ----------------------------------------------------------
HOST=127.0.0.1
PROMPT="Fold clothes"
STEP_RATE=25
CHUNK_SIZE_EXECUTE=20
INTERPOLATE=false
RECORD=true
RECORD_DIR="${REPO_ROOT}/inference_data/managed_sync"
DAGGER=true

# --- UPLOAD CONFIG -------------------------------------------------------------
# Set UPLOAD_ENABLED=false to run without remote upload.
UPLOAD_ENABLED=true
UPLOAD_REMOTE=""              # Example: user@server
UPLOAD_REMOTE_DIR=""          # Example: /data/airbot/mcap/managed_sync
UPLOAD_INTERVAL_SECONDS=10

# --- WATCH / RESTART CONFIG ----------------------------------------------------
CHECKPOINT_POLL_SECONDS=10
CHECKPOINT_STABLE_SECONDS=20
STOP_GRACE_SECONDS=30
# ------------------------------------------------------------------------------

SERVER_PID=""
INFER_PID=""
UPLOAD_PID=""
STOPPING=false
RUN_ID=""

mkdir -p logs "${TMP_ROOT}" "${TMP_ROOT}/jax_cache" "${TMP_ROOT}/xdg_cache" "${RECORD_DIR}"
LOG_FILE="logs/infer_sync_managed_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee "$LOG_FILE") 2>&1

log() {
    printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

die() {
    log "ERROR: $*"
    exit 1
}

validate_config() {
    [[ -n "${POLICY_CONFIG}" ]] || die "POLICY_CONFIG is empty."
    [[ -n "${CHECKPOINT_DIR}" ]] || die "CHECKPOINT_DIR is empty."
    [[ -n "${CHECKPOINT_WATCH_DIR}" ]] || die "CHECKPOINT_WATCH_DIR is empty."
    [[ -d "${CHECKPOINT_DIR}" ]] || die "CHECKPOINT_DIR does not exist: ${CHECKPOINT_DIR}"
    [[ -d "${CHECKPOINT_WATCH_DIR}" ]] || die "CHECKPOINT_WATCH_DIR does not exist: ${CHECKPOINT_WATCH_DIR}"
    [[ "${RECORD}" == "true" ]] || log "WARNING: RECORD is not true; no MCAP files will be produced."
    if [[ "${UPLOAD_ENABLED}" == "true" ]]; then
        command -v rsync >/dev/null || die "rsync is required for upload but was not found."
        command -v ssh >/dev/null || die "ssh is required for upload but was not found."
        [[ -n "${UPLOAD_REMOTE}" ]] || die "UPLOAD_REMOTE is empty. Set it to user@server or set UPLOAD_ENABLED=false."
        [[ -n "${UPLOAD_REMOTE_DIR}" ]] || die "UPLOAD_REMOTE_DIR is empty. Set the remote storage directory."
    fi
}

checkpoint_signature() {
    if [[ ! -d "${CHECKPOINT_WATCH_DIR}" ]]; then
        printf 'missing:%s\n' "${CHECKPOINT_WATCH_DIR}"
        return
    fi

    # Metadata signature: fast enough for frequent polling and avoids hashing
    # large checkpoint payloads. Includes symlink targets via find -L.
    find -L "${CHECKPOINT_WATCH_DIR}" -mindepth 1 \
        -printf '%y %T@ %s %p\n' 2>/dev/null \
        | sort \
        | sha256sum \
        | awk '{print $1}'
}

start_policy_server() {
    local policy_log="logs/managed_serve_policy_${RUN_ID}.log"
    mkdir -p "${TMP_ROOT}" "${TMP_ROOT}/jax_cache" "${TMP_ROOT}/xdg_cache"

    log "Starting policy server: config=${POLICY_CONFIG}, checkpoint=${CHECKPOINT_DIR}, port=${PORT}"
    setsid env \
        TMPDIR="${TMP_ROOT}" \
        TEMP="${TMP_ROOT}" \
        TMP="${TMP_ROOT}" \
        XDG_CACHE_HOME="${TMP_ROOT}/xdg_cache" \
        JAX_COMPILATION_CACHE_DIR="${TMP_ROOT}/jax_cache" \
        uv run scripts/serve_policy.py \
            --port "${PORT}" \
            policy:checkpoint \
            --policy.config "${POLICY_CONFIG}" \
            --policy.dir "${CHECKPOINT_DIR}" \
        >> "${policy_log}" 2>&1 &
    SERVER_PID=$!
    log "Policy server PID=${SERVER_PID}, log=${policy_log}"
}

start_inference() {
    local infer_log="logs/managed_infer_sync_${RUN_ID}.log"
    local cmd=(
        python airbot_inference_sync.py
        --policy-config.host "${HOST}"
        --policy-config.port "${PORT}"
        --prompt "${PROMPT}"
        --step-rate "${STEP_RATE}"
        --chunk-size-execute "${CHUNK_SIZE_EXECUTE}"
    )

    if [[ "${INTERPOLATE}" == "true" ]]; then
        cmd+=(--interpolate)
    fi
    if [[ "${RECORD}" == "true" ]]; then
        cmd+=(--record.record-data --record.save-dir "${RECORD_DIR}")
    fi
    if [[ "${DAGGER}" == "true" ]]; then
        cmd+=(--dagger.enable)
    fi

    log "Starting sync inference: record_dir=${RECORD_DIR}, dagger=${DAGGER}"
    cd examples/airbot
    setsid "${cmd[@]}" >> "${REPO_ROOT}/${infer_log}" 2>&1 &
    INFER_PID=$!
    cd "${REPO_ROOT}"
    log "Sync inference PID=${INFER_PID}, log=${infer_log}"
}

start_rollout() {
    RUN_ID="$(date +%Y%m%d_%H%M%S)"
    start_policy_server
    start_inference
}

wait_for_exit_or_timeout() {
    local pid="$1"
    local seconds="$2"
    local name="$3"
    local elapsed=0

    while kill -0 "${pid}" 2>/dev/null; do
        if (( elapsed >= seconds )); then
            return 1
        fi
        sleep 1
        elapsed=$((elapsed + 1))
    done
    wait "${pid}" 2>/dev/null || true
    log "${name} exited."
    return 0
}

stop_process_group() {
    local pid="$1"
    local name="$2"

    [[ -n "${pid}" ]] || return 0
    if ! kill -0 "${pid}" 2>/dev/null; then
        wait "${pid}" 2>/dev/null || true
        return 0
    fi

    log "Stopping ${name} PID=${pid} with SIGINT..."
    kill -INT "-${pid}" 2>/dev/null || true
    if wait_for_exit_or_timeout "${pid}" "${STOP_GRACE_SECONDS}" "${name}"; then
        return 0
    fi

    log "${name} did not exit after ${STOP_GRACE_SECONDS}s; sending SIGTERM..."
    kill -TERM "-${pid}" 2>/dev/null || true
    if wait_for_exit_or_timeout "${pid}" 10 "${name}"; then
        return 0
    fi

    log "${name} still running; sending SIGKILL..."
    kill -KILL "-${pid}" 2>/dev/null || true
    wait "${pid}" 2>/dev/null || true
}

stop_rollout() {
    stop_process_group "${INFER_PID}" "sync inference"
    stop_process_group "${SERVER_PID}" "policy server"
    INFER_PID=""
    SERVER_PID=""
}

ensure_remote_dir() {
    local quoted_dir
    printf -v quoted_dir '%q' "${UPLOAD_REMOTE_DIR}"
    ssh "${UPLOAD_REMOTE}" "mkdir -p ${quoted_dir}"
}

upload_once() {
    rsync -az --prune-empty-dirs \
        --include='*/' \
        --include='*.mcap' \
        --exclude='*' \
        "${RECORD_DIR%/}/" \
        "${UPLOAD_REMOTE}:${UPLOAD_REMOTE_DIR%/}/"
}

upload_loop() {
    log "MCAP uploader started: ${RECORD_DIR} -> ${UPLOAD_REMOTE}:${UPLOAD_REMOTE_DIR}"
    while true; do
        if ! ensure_remote_dir || ! upload_once; then
            log "WARNING: upload failed; will retry in ${UPLOAD_INTERVAL_SECONDS}s."
        fi
        sleep "${UPLOAD_INTERVAL_SECONDS}"
    done
}

start_uploader() {
    if [[ "${UPLOAD_ENABLED}" != "true" ]]; then
        log "MCAP uploader disabled."
        return 0
    fi
    upload_loop &
    UPLOAD_PID=$!
    log "Uploader PID=${UPLOAD_PID}"
}

stop_uploader() {
    [[ -n "${UPLOAD_PID}" ]] || return 0
    if kill -0 "${UPLOAD_PID}" 2>/dev/null; then
        log "Stopping uploader PID=${UPLOAD_PID}..."
        kill "${UPLOAD_PID}" 2>/dev/null || true
        wait "${UPLOAD_PID}" 2>/dev/null || true
    fi
    UPLOAD_PID=""
}

cleanup() {
    if [[ "${STOPPING}" == "true" ]]; then
        return
    fi
    STOPPING=true
    log "Shutting down managed rollout..."
    stop_rollout
    stop_uploader
}

trap cleanup EXIT INT TERM

main() {
    validate_config
    log "Logging to ${LOG_FILE}"
    log "Checkpoint watch dir: ${CHECKPOINT_WATCH_DIR}"

    local last_signature
    last_signature="$(checkpoint_signature)"

    start_uploader
    start_rollout

    while true; do
        sleep "${CHECKPOINT_POLL_SECONDS}"

        if [[ -n "${INFER_PID}" ]] && ! kill -0 "${INFER_PID}" 2>/dev/null; then
            log "Sync inference exited; stopping manager."
            stop_rollout
            exit 0
        fi
        if [[ -n "${SERVER_PID}" ]] && ! kill -0 "${SERVER_PID}" 2>/dev/null; then
            log "Policy server exited unexpectedly; stopping manager."
            stop_rollout
            exit 1
        fi
        if [[ "${UPLOAD_ENABLED}" == "true" ]] && [[ -n "${UPLOAD_PID}" ]] && ! kill -0 "${UPLOAD_PID}" 2>/dev/null; then
            log "Uploader exited unexpectedly; restarting uploader."
            wait "${UPLOAD_PID}" 2>/dev/null || true
            UPLOAD_PID=""
            start_uploader
        fi

        local current_signature
        current_signature="$(checkpoint_signature)"
        if [[ "${current_signature}" == "${last_signature}" ]]; then
            continue
        fi

        log "Checkpoint update detected; waiting ${CHECKPOINT_STABLE_SECONDS}s for files to settle..."
        sleep "${CHECKPOINT_STABLE_SECONDS}"

        local stable_signature
        stable_signature="$(checkpoint_signature)"
        if [[ "${stable_signature}" != "${current_signature}" ]]; then
            log "Checkpoint is still changing; continuing to watch."
            continue
        fi

        log "Checkpoint update is stable; restarting policy server and sync inference."
        last_signature="${stable_signature}"
        stop_rollout
        start_rollout
    done
}

main "$@"
