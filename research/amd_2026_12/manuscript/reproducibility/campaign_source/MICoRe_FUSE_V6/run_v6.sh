#!/usr/bin/env bash
set -euo pipefail
cd /root/MICoRe_FUSE_AMD10H_FAST
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 MICORE_V5_EP_BATCH="${MICORE_V5_EP_BATCH:-16}"
hours="${1:-3}"
mode="${2:-explore}"
python -c 'import sys; assert .1 <= float(sys.argv[1]) <= 12' "$hours"
case "$mode" in explore) extra=();; confirm) extra=(--confirm);; *) echo 'Use explore or confirm'; exit 2;; esac
out=/root/micore_v6_results
exec 9>/root/micore_v6.lock
flock -n 9 || { echo 'V6 already running'; exit 2; }
if pgrep -f '^python -u (v3_1|v4|v5)\.py( |$)' >/dev/null; then echo 'Another campaign running'; exit 2; fi
if [[ "$mode" == confirm && ! -f "$out/FROZEN_PROTOCOL.json" ]]; then echo 'No frozen protocol; complete exploration first'; exit 2; fi
set +e
timeout --signal=TERM --kill-after=30s "${hours}h" python -u v6.py --repo "$PWD/MICoRe" --prepared "$PWD/staged/prepared.json" --v3 /root/micore_v3_1_results --v5 /root/micore_v5_results --out "$out" --hours "$hours" --epochs 20 --physical-epochs 25 "${extra[@]}"
rc=$?
set -e
if [[ -d "$out" ]]; then
  echo "$rc" > "$out/launcher_exit_code.txt"
  (cd "$out" && find . -type f ! -name SHA256SUMS ! -name METRICS_SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
  (cd "$out" && find . -type f \( -name '*.json' -o -name '*.txt' \) -print0 | sort -z | xargs -0 sha256sum > METRICS_SHA256SUMS)
  (cd "$out" && find . -type f \( -name '*.json' -o -name '*.txt' -o -name METRICS_SHA256SUMS \) -print0 | tar --null -T - -czf "/root/micore_v6_${mode}_metrics.tar.gz.tmp")
  mv "/root/micore_v6_${mode}_metrics.tar.gz.tmp" "/root/micore_v6_${mode}_metrics.tar.gz"
  (cd /root && sha256sum "micore_v6_${mode}_metrics.tar.gz" > "micore_v6_${mode}_metrics.tar.gz.sha256")
fi
echo "V6_LAUNCHER_EXIT_CODE=$rc"
exit "$rc"
