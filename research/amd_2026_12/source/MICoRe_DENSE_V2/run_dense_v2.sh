#!/usr/bin/env bash
set -euo pipefail
cd /root/MICoRe_FUSE_AMD10H_FAST
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 MICORE_TRAIN_BATCH=512 MICORE_EVAL_BATCH=128 MICORE_HYP_BATCH=2048 PYTHONUNBUFFERED=1
hours=${1:-3}
[[ "$hours" =~ ^[0-9]+$ ]] && (( hours >= 1 && hours <= 10 )) || { echo 'Hours must be an integer 1–10'; exit 2; }
out=/root/micore_dense_v2_results
[ ! -e "$out" ] || { echo 'Output already exists; preserve it and use a new path'; exit 2; }
set +e
timeout --signal=TERM --kill-after=15s "${hours}h" python -u dense_v2.py --repo "$PWD/MICoRe" --prepared "$PWD/staged/prepared.json" --out "$out" --hours "$hours" --epochs 20
rc=$?
set -e
if [ -d "$out" ]; then
  echo "$rc" > "$out/launcher_exit_code.txt"
  (cd "$out" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
  tar -czf "$out.tar.gz" -C /root "$(basename "$out")"
  (cd /root && sha256sum "$(basename "$out").tar.gz" > "$(basename "$out").tar.gz.sha256")
fi
exit "$rc"
