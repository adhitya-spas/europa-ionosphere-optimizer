#!/usr/bin/env bash
set -u  # error on unset vars (but do NOT exit on command failure)

# -----------------------------
# Config you might tweak
# -----------------------------
PY="${PY:-python3}"          # or python3
PIPE="${PIPE:-pipeline_main.py}"
WORKERS_DEFAULT="${WORKERS_DEFAULT:-2}"

PLOT_PUB="${PLOT_PUB:-plot_publication_figures.py}"
PLOT_ADV="${PLOT_ADV:-plot_advanced_results.py}"

ARCHIVE_ROOT="${ARCHIVE_ROOT:-runs_archive}"
TIMESTAMP="$(date +"%Y%m%d_%H%M%S")"
MASTER_LOG="${ARCHIVE_ROOT}/master_${TIMESTAMP}.log"

# If you want a clean results/ before every run, set CLEAN_RESULTS=1
CLEAN_RESULTS="${CLEAN_RESULTS:-0}"

# -----------------------------
# Helpers
# -----------------------------
mkdir -p "${ARCHIVE_ROOT}"

log() {
  echo "[$(date +"%F %T")] $*" | tee -a "${MASTER_LOG}"
}

safe_run() {
  # Run a command, log it, but continue on failure
  local desc="$1"; shift
  log "RUN: ${desc}"
  log "CMD: $*"
  "$@" >> "${MASTER_LOG}" 2>&1
  local rc=$?
  if [[ $rc -ne 0 ]]; then
    log "ERROR (rc=${rc}): ${desc}"
  else
    log "OK: ${desc}"
  fi
  return $rc
}

snapshot_results() {
  local outdir="$1"
  mkdir -p "${outdir}"

  if [[ -d "results" ]]; then
    # Copy results folder
    cp -r "results" "${outdir}/" >> "${MASTER_LOG}" 2>&1 || true
  else
    log "WARN: results/ missing, nothing to snapshot."
  fi

  # Optional: also capture key artifacts (uncomment if you want)
  # cp -r "models/" "${outdir}/models/" >> "${MASTER_LOG}" 2>&1 || true
  # cp "data/train_dataset.csv" "data/val_dataset.csv" "${outdir}/" >> "${MASTER_LOG}" 2>&1 || true

  log "SNAPSHOT SAVED: ${outdir}"
}

run_plots() {
  # Run plot scripts (do not fail the whole suite if they error)
  if [[ -f "${PLOT_PUB}" ]]; then
    safe_run "Plot publication figures" "${PY}" "${PLOT_PUB}"
  else
    log "WARN: ${PLOT_PUB} not found; skipping."
  fi

  if [[ -f "${PLOT_ADV}" ]]; then
    safe_run "Plot advanced results" "${PY}" "${PLOT_ADV}"
  else
    log "WARN: ${PLOT_ADV} not found; skipping."
  fi
}

run_case() {
  local n_total="$1"
  local m_train="$2"
  local m_val="$3"
  local seed="$4"
  local workers="$5"
  local tag="$6"
  local extra_steps="${7:-}"

  local seed2
  seed2="$(printf "%02d" "${seed}")"

  local run_name="results_n${n_total}_m${m_train}_v${m_val}_seed${seed2}_${tag}_${TIMESTAMP}"
  local outdir="${ARCHIVE_ROOT}/${run_name}"

  log "============================================================"
  log "CASE START: ${run_name}"
  log "============================================================"

  if [[ "${CLEAN_RESULTS}" == "1" ]]; then
    log "Cleaning results/ before run (CLEAN_RESULTS=1)"
    rm -rf results
  fi
  mkdir -p results
  
  # Ensure we have a clean state for checkpoints too
  mkdir -p checkpoints

  # Build step list
  # Always run dataset,train,bo; optionally add baselines/nonml
  local steps="dataset,train,bo"
  if [[ -n "${extra_steps}" ]]; then
    steps="${steps},${extra_steps}"
  fi

  safe_run "Pipeline run (${run_name})" \
    "${PY}" "${PIPE}" \
      --n_total "${n_total}" \
      --M_train "${m_train}" \
      --M_val "${m_val}" \
      --seed "${seed}" \
      --max_workers "${workers}" \
      --steps "${steps}"

  # Generate plots after run (these should read results/*.csv)
  run_plots

  # Snapshot results/ (after plots so figures are included)
  snapshot_results "${outdir}"

  log "CASE END: ${run_name}"
}

# -----------------------------
# Sanity checks (non-fatal)
# -----------------------------
log "Starting overnight suite: ${TIMESTAMP}"
log "Python: ${PY}"
log "Pipeline: ${PIPE}"
log "Workers default: ${WORKERS_DEFAULT}"
log "Archive root: ${ARCHIVE_ROOT}"
log "Master log: ${MASTER_LOG}"

if [[ ! -f "${PIPE}" ]]; then
  log "FATAL: pipeline script not found: ${PIPE}"
  log "Fix PIPE=... or run from repo root."
  exit 1
fi

# -----------------------------
# Final run set
# -----------------------------

# A) Robustness: main config replicated across 5 seeds
log "Starting robustness tests with 5 different seeds..."
run_case 150 5 2 0 "${WORKERS_DEFAULT}" "replicate"
run_case 150 5 2 1 "${WORKERS_DEFAULT}" "replicate"
run_case 150 5 2 2 "${WORKERS_DEFAULT}" "replicate_with_trade_study" "baselines,nonml"
run_case 150 5 2 3 "${WORKERS_DEFAULT}" "replicate"
run_case 150 5 2 4 "${WORKERS_DEFAULT}" "replicate"

# B) Scaling: more scenarios + stronger validation
log "Starting scaling test with more scenarios..."
run_case 200 5 3 0 "${WORKERS_DEFAULT}" "more_scenarios_stronger_val"

# C) Design coverage: more designs per scenario
log "Starting design coverage test with more designs per scenario..."
run_case 150 10 2 0 "${WORKERS_DEFAULT}" "more_designs"

log "All runs complete. Archive at: ${ARCHIVE_ROOT}"
