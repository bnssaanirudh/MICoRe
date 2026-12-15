#!/usr/bin/env bash
set -euo pipefail
cd /root
exec 9>/root/micore_v5_hydraulic.lock
flock -n 9 || { echo 'Hydraulic staging already running'; exit 2; }
f=micore_v5_hydraulic.zip
if [[ -f "$f" ]]; then
  unzip -tq "$f"
  sha256sum "$f"
  exit 0
fi
url='https://archive.ics.uci.edu/static/public/447/condition%2Bmonitoring%2Bof%2Bhydraulic%2Bsystems.zip'
# The official source publishes 73.1 MB; resume partial transfers, never expose a partial file to the runner.
curl -fL --connect-timeout 30 --max-time 3600 --retry 2 --retry-delay 3 -C - -o "$f.part" "$url"
unzip -tq "$f.part"
mv "$f.part" "$f"
sha256sum "$f" > "$f.sha256"
cat "$f.sha256"
