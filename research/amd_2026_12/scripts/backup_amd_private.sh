#!/usr/bin/env bash
# Run inside ROCm container after all MICoRe jobs finish; private artifacts only.
set -euo pipefail
umask 077
cd /root
stamp=$(date -u +%Y%m%dT%H%M%SZ)
out="/root/micore_private_backup_$stamp"
mkdir -m 700 "$out"
shopt -s nullglob
candidates=(/root/micore_*_results /root/micore_*_results.tar.gz /root/micore_*_results.tar.gz.sha256 /root/micore_v*_metrics.tar.gz /root/micore_v*_metrics.tar.gz.sha256 /root/micore_fast_cpu_evidence.tar.gz /root/micore_fast_cpu_evidence.tar.gz.sha256)
paths=()
for p in "${candidates[@]}"; do
  [[ -e "$p" && ! -L "$p" ]] || continue
  paths+=("${p#/root/}")
done
[[ -d /root/micore_v6_results && -d /root/micore_v5_results && ${#paths[@]} -gt 0 ]] || { echo "Required result directories not found; inspect actual paths." >&2; exit 1; }
# No credential archive, raw dataset directories or symlink targets.
tar -C /root --exclude=".env" --exclude=".env.*" --exclude="*.pem" --exclude="*.key" --exclude=".ssh" --exclude=".git" --exclude="credentials*" --exclude="*token*" -czf "$out/results.tar.gz" -- "${paths[@]}"
find /root/MICoRe_FUSE_AMD10H_FAST -maxdepth 1 -type f \( -name "*.py" -o -name "*.sh" -o -name "*.md" -o -name "*.original" -o -name "*.before_miopen_fix" \) -printf "%P\0" | tar -C /root/MICoRe_FUSE_AMD10H_FAST -czf "$out/source.tar.gz" --null -T -
python -V > "$out/python.txt" 2>&1
python -m pip freeze > "$out/pip-freeze.PRIVATE.txt"
python - <<'PY' > "$out/gpu.json"
import json, torch
print(json.dumps({"torch":torch.__version__,"hip":torch.version.hip,"cuda_available":torch.cuda.is_available(),"device":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},indent=2))
PY
(cd "$out"; sha256sum results.tar.gz source.tar.gz python.txt pip-freeze.PRIVATE.txt gpu.json > SHA256SUMS; sha256sum -c SHA256SUMS)
tar -tzf "$out/results.tar.gz" >/dev/null
tar -tzf "$out/source.tar.gz" >/dev/null
printf "\nPrivate backup prepared: %s\nCopy it OFF the instance, verify SHA256SUMS on destination and inspect checkpoint/trace files before shutdown. Do not publish or delete originals.\n" "$out"
