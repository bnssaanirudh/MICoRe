#!/usr/bin/env bash
# Usage: bash run_amd.sh REPO PREPARED_JSON OUTPUT_DIR [extra campaign flags]
set -euo pipefail
# Avoid host thread oversubscription; keep FP32 numerical behavior by default.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
export MICORE_TRAIN_BATCH=${MICORE_TRAIN_BATCH:-256}
export MICORE_EVAL_BATCH=${MICORE_EVAL_BATCH:-128}
export MICORE_HYP_BATCH=${MICORE_HYP_BATCH:-2048}
if [ "$#" -lt 3 ]; then echo 'Usage: bash run_amd.sh REPO PREPARED_JSON OUTPUT_DIR [extra campaign flags]' >&2; exit 2; fi
repo=$(realpath "$1"); prep=$(realpath "$2"); out=$(realpath -m "$3"); shift 3
here=$(cd "$(dirname "$0")" && pwd)
if [ -e "$out" ]; then echo 'Use a fresh output directory' >&2; exit 2; fi
for arg in "$@"; do case "$arg" in --allow-cpu|--hours|--hours=*) echo 'AMD-only launcher fixes the ten-hour limit' >&2; exit 2;; esac; done
mkdir -p "$(dirname "$out")"
log="${out}.log"; hw="${out}.hardware.txt"
{ date -u; uname -a; command -v rocm-smi >/dev/null && rocm-smi || true; python -c 'import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available()); assert torch.version.hip and torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'; } > "$hw" 2>&1
set +e
timeout --signal=TERM --kill-after=15s 10h python -u "$here/campaign.py" --repo "$repo" --prepared "$prep" --out "$out" --hours 10 "$@" 2>&1 | tee "$log"
rc=${PIPESTATUS[0]}
set -e
if [ -d "$out" ]; then
  printf '%s\n' "$rc" > "$out/launcher_exit_code.txt"
  cp "$hw" "$out/hardware.txt"; cp "$log" "$out/launcher.log"
  python "$here/summarize.py" --out "$out" || echo 'Summary failed; preserve original traces' >&2
  (cd "$out" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
  tar -czf "${out}.tar.gz" -C "$(dirname "$out")" "$(basename "$out")"
  (cd "$(dirname "$out")" && sha256sum "$(basename "$out").tar.gz" > "$(basename "$out").tar.gz.sha256")
fi
exit "$rc"
