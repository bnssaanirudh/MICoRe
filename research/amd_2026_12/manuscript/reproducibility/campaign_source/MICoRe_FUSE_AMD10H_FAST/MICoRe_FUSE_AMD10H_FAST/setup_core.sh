#!/usr/bin/env bash
# Run on a CPU staging machine or on the GPU host if staging elsewhere is impossible.
set -euo pipefail
cd "$(dirname "$0")"
repo=${1:-MICoRe}
if ! command -v Rscript >/dev/null || ! command -v git >/dev/null || ! command -v curl >/dev/null; then
  echo 'Install git, curl, r-base and ca-certificates first (apt-get install -y git curl r-base ca-certificates).' >&2; exit 2
fi
python -m pip install numpy pandas scikit-learn h5py pytest
if [ ! -d "$repo/.git" ]; then git clone https://github.com/bnssaanirudh/MICoRe.git "$repo"; fi
if [ -n "$(git -C "$repo" status --porcelain --untracked-files=no)" ]; then echo 'Tracked files changed; use a separate clean checkout.' >&2; exit 2; fi
git -C "$repo" checkout --detach 0baee71b52cf28458704e2e13d9ed91791861646
python -u prepare.py --repo "$repo" --out staged 2>&1 | tee preparation.log
if [ ! -e cpu_results/provenance.json ]; then
  if [ -d cpu_results ] && [ -n "$(ls -A cpu_results)" ]; then echo 'Partial CPU results exist; preserve/rename cpu_results before retry.' >&2; exit 2; fi
  python -u cpu_baselines.py --repo "$repo" --prepared staged/prepared.json --out cpu_results 2>&1 | tee cpu_baselines.log
else
  echo 'Existing CPU baseline evidence found; verify it matches current staging before relying on it.'
fi
