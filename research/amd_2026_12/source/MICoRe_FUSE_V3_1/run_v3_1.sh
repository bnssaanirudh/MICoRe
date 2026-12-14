#!/usr/bin/env bash
set -euo pipefail
cd /root/MICoRe_FUSE_AMD10H_FAST
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 MICORE_V3_BATCH=512
hours=${1:-3}
[[ "$hours" =~ ^[0-9]+$ ]] && (( hours >= 1 && hours <= 10 )) || { echo "hours: integer 1-10"; exit 2; }
out=/root/micore_v3_1_results
exec 9>/root/micore_v3.lock
flock -n 9 || { echo "V3.1 already running"; exit 2; }
set +e
timeout --signal=TERM --kill-after=15s "${hours}h" python -u v3_1.py --repo "$PWD/MICoRe" --prepared "$PWD/staged/prepared.json" --out "$out" --hours "$hours" --epochs 20
rc=$?
set -e
if [[ -d "$out" ]]; then
    echo "$rc" > "$out/launcher_exit_code.txt"
    (cd "$out" && find . -type f ! -name SHA256SUMS ! -name METRICS_SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
    (cd "$out" && find . -type f \( -name '*.json' -o -name '*.txt' \) ! -name 'METRICS_SHA256SUMS' -print0 | sort -z | xargs -0 sha256sum > METRICS_SHA256SUMS)
    (cd "$out" && find . -type f \( -name '*.json' -o -name '*.txt' -o -name METRICS_SHA256SUMS \) -print0 | tar --null -T - -czf /root/micore_v3_1_metrics.tar.gz.tmp)
    mv /root/micore_v3_1_metrics.tar.gz.tmp /root/micore_v3_1_metrics.tar.gz
    (cd /root && sha256sum micore_v3_1_metrics.tar.gz > micore_v3_1_metrics.tar.gz.sha256)
    # Full traces and model weights can be large; pack separately on demand.
fi
exit "$rc"
