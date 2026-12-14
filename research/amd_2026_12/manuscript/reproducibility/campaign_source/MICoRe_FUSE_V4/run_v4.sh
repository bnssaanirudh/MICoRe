#!/usr/bin/env bash
set -euo pipefail
cd /root/MICoRe_FUSE_AMD10H_FAST
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export MICORE_V4_BATCH="${MICORE_V4_BATCH:-64}"
hours=${1:-5.5}
[[ "$hours" =~ ^[0-9]+([.][0-9]+)?$ ]] || { echo "Usage: bash run_v4.sh 5.5"; exit 2; }
python -c 'import sys; assert .05<=float(sys.argv[1])<=10' "$hours"
out=/root/micore_v4_results
exec 9>/root/micore_v3.lock
flock -n 9 || { echo "Another V3.1/V4 campaign holds lock"; exit 2; }
set +e
timeout --signal=TERM --kill-after=15s "${hours}h" python -u v4.py --repo "$PWD/MICoRe" --prepared "$PWD/staged/prepared.json" --out "$out" --hours "$hours" --epochs 20
rc=$?
set -e
if [[ -d "$out" ]]; then
    echo "$rc" > "$out/launcher_exit_code.txt"
    (cd "$out" && find . -type f ! -name SHA256SUMS ! -name METRICS_SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
    (cd "$out" && find . -type f \( -name '*.json' -o -name '*.txt' \) -print0 | sort -z | xargs -0 sha256sum > METRICS_SHA256SUMS)
    (cd "$out" && find . -type f \( -name '*.json' -o -name '*.txt' -o -name METRICS_SHA256SUMS \) -print0 | tar --null -T - -czf /root/micore_v4_metrics.tar.gz.tmp)
    mv /root/micore_v4_metrics.tar.gz.tmp /root/micore_v4_metrics.tar.gz
    (cd /root && sha256sum micore_v4_metrics.tar.gz > micore_v4_metrics.tar.gz.sha256)
fi
echo "V4_LAUNCHER_EXIT_CODE=$rc"
exit "$rc"
