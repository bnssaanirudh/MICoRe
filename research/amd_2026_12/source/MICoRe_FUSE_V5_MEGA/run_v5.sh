#!/usr/bin/env bash
set -euo pipefail
cd /root/MICoRe_FUSE_AMD10H_FAST
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 MICORE_V5_EP_BATCH="${MICORE_V5_EP_BATCH:-16}"
hours="${1:-6}"
python -c 'import sys; x=float(sys.argv[1]); assert 0.1 <= x <= 12' "$hours"
out=/root/micore_v5_results
exec 9>/root/micore_v5.lock
flock -n 9 || { echo 'V5 already running'; exit 2; }
# V3/V4 are prerequisites, not overwritten. Check for currently active runners before launch.
if pgrep -f '^python -u (v3_1|v4)\.py( |$)' >/dev/null; then echo 'Another campaign still running'; exit 2; fi
set +e
timeout --signal=TERM --kill-after=30s "${hours}h" python -u v5.py --repo "$PWD/MICoRe" --prepared "$PWD/staged/prepared.json" --v3 /root/micore_v3_1_results --out "$out" --hours "$hours" --epochs 15 --physical-epochs 30
rc=$?
set -e
if [[ -d "$out" ]]; then
  echo "$rc" > "$out/launcher_exit_code.txt"
  # Full hashes preserved locally. Compact archive excludes model weights and raw prediction arrays.
  (cd "$out" && find . -type f ! -name SHA256SUMS ! -name METRICS_SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
  (cd "$out" && find . -type f \( -name '*.json' -o -name '*.txt' \) -print0 | sort -z | xargs -0 sha256sum > METRICS_SHA256SUMS)
  (cd "$out" && find . -type f \( -name '*.json' -o -name '*.txt' -o -name METRICS_SHA256SUMS \) -print0 | tar --null -T - -czf /root/micore_v5_metrics.tar.gz.tmp)
  mv /root/micore_v5_metrics.tar.gz.tmp /root/micore_v5_metrics.tar.gz
  (cd /root && sha256sum micore_v5_metrics.tar.gz > micore_v5_metrics.tar.gz.sha256)
fi
echo "V5_LAUNCHER_EXIT_CODE=$rc"
exit "$rc"
