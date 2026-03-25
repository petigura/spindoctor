#!/usr/bin/env bash
# Run per-star fits in parallel (one conda/Julia process per star). Each job fits all 20 Doyle
# lines (independent-lines-20), not only the four Fe windows in fitting-independent-lines.
# Usage (from this directory):
#   ./run_parallel_doyle_sample.sh uniform   # least-squares only
#   ./run_parallel_doyle_sample.sh lit       # MAP + literature v sin i prior (lit_vsini)
#   ./run_parallel_doyle_sample.sh all       # both, sequentially
#
# Stars: ASTERO subsample KICs from velocimeter sample.csv (sample=ASTERO) that have KPF L1+L2 on disk
# (see ../doyle-kpf/doyle_kpf_discover.py). Only stars with
# ../doyle-kpf/output/{STAR}_kpf.npz are fitted (run ../doyle-kpf/load_kpf_doyle.py first).
#
# Parallelism: MAX_PARALLEL jobs at once (default 6). BLAS/OpenMP limited to 1 thread
# per process so total CPU use stays bounded.
set -u
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"
KPF_OUT="${SCRIPT_DIR}/../doyle-kpf/output"
export PYTHONPATH="${SCRIPT_DIR}/../doyle-kpf${PYTHONPATH:+:$PYTHONPATH}"
export PYTHON_JULIACALL_HANDLE_SIGNALS=yes
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
MAX_PARALLEL="${MAX_PARALLEL:-6}"

# Use conda env Python so doyle_kpf_discover (numpy, etc.) imports succeed.
PY_DISCOVER=(conda run --no-capture-output -n spindoctor python)
STARS_ALL=($("${PY_DISCOVER[@]}" -c "from doyle_kpf_discover import discover_astero_kpf_targets; print(' '.join(discover_astero_kpf_targets()))"))
if [ "${#STARS_ALL[@]}" -eq 0 ]; then
  echo "ERROR: discover_astero_kpf_targets returned no stars (check L1/L2 paths)." >&2
  exit 1
fi
STARS=()
for s in "${STARS_ALL[@]}"; do
  if [[ -f "${KPF_OUT}/${s}_kpf.npz" ]]; then
    STARS+=("$s")
  else
    echo "WARNING: skip ${s} (no ${KPF_OUT}/${s}_kpf.npz); run load_kpf_doyle.py in ../doyle-kpf/ first" >&2
  fi
done
if [ "${#STARS[@]}" -eq 0 ]; then
  echo "ERROR: no stars with *_kpf.npz under ${KPF_OUT}" >&2
  exit 1
fi
echo "Discovered on L1+L2: ${STARS_ALL[*]}"
echo "Fitting (have npz): ${STARS[*]}"
echo "MAX_PARALLEL=${MAX_PARALLEL}"

run_uniform() {
  echo "=== Parallel uniform (max ${MAX_PARALLEL} jobs) ===" $(date -Iseconds)
  printf '%s\n' "${STARS[@]}" | xargs -P "${MAX_PARALLEL}" -I{} \
    conda run --no-capture-output -n spindoctor python -u fit_independent_lines.py --stars {}
  echo "=== Uniform finished ===" $(date -Iseconds)
}

run_lit_prior() {
  echo "=== Parallel literature v sin i prior (max ${MAX_PARALLEL} jobs) ===" $(date -Iseconds)
  printf '%s\n' "${STARS[@]}" | xargs -P "${MAX_PARALLEL}" -I{} \
    conda run --no-capture-output -n spindoctor python -u fit_independent_lines.py --vsini-prior lit --stars {}
  echo "=== lit prior finished ===" $(date -Iseconds)
}

case "${1:-all}" in
  uniform) run_uniform ;;
  lit|doyle) run_lit_prior ;;  # doyle: backward compat alias
  all) run_uniform; run_lit_prior ;;
  *)
    echo "usage: $0 [uniform|lit|all]  (doyle accepted as alias for lit)"
    exit 1
    ;;
esac
