# MICoRe-FUSE AMD 10-hour exploratory research campaign

**Prepared 14 December 2026.** This package contains executable research code and synthetic-fixture software validation, not new benchmark results. It requires a live AMD ROCm environment and actual checksum-verified published data. It does not modify GitHub or start a paid machine. The 10-hour budget is an initial hard ceiling, not a promise to finish every job or an instruction to burn unused GPU time.

## 1. Source and scientific status

Repository: https://github.com/bnssaanirudh/MICoRe ; pin `0baee71b52cf28458704e2e13d9ed91791861646` (latest stacked development PR #3 inspected). Original frozen results are not altered. This is **exploratory**: cross-fault seed independence and new confirmatory protocol are unresolved. Reserved Rieth groups cannot be read by the campaign. Chambers and LiU-ICE recordings were used in previous work and are re-used for exploratory evaluation only. Simulation benchmarks are published simulation data, not real-world measurements. The two physical benchmarks provide real measurements. The physical signature projection is derived from the published Chambers structure; it is not a claim of direct sensor-to-sensor physical edges. Decision-aware acquisition is an original pilot, not a reproduction of EDDI or GSM. No safety or formal risk certificate is issued.

| Source | Role | Reference |
|---|---|---|
| Rieth TEP (all 21 classes) | Early diagnosis, budget, headroom, temporal, revision and stress tests | https://doi.org/10.7910/DVN/6C3JR1 |
| Causal Chambers light tunnel | Physical signatures and graph projection controls | https://github.com/juangamella/causal-chamber ; https://doi.org/10.1038/s42256-024-00964-x |
| LiU-ICE 2027 | Measured engine data; WLTP→FTP exploratory shift, common classes only | https://vehsys.gitlab-pages.liu.se/dx_safeprocess_benchmarks/liuice/ |
| Reinartz DTU TEP, optional modes 1 and 2 | Matched-magnitude operating-mode shift | https://doi.org/10.11583/DTU.13385936.v1 ; https://api.figshare.com/v2/articles/13385936 |

## 2. Prepare on a CPU machine before paying for GPU

Use Linux, Python 3.12, R (`Rscript`), curl, git, sufficient disk and RAM (recommend 16 GB RAM and 20 GB disk for the core datasets plus output; optional DTU needs at least 55 GB additional free disk). The pinned original repository's raw manifest hashes are authoritative; `prepare.py` downloads/resumes, verifies the original bytes, runs its original R conversion and invokes its real metadata-grid audit. It refuses a modified tracked repository. Do not replace manifest pins to make a download pass. If a partial checksum fails, inspect or remove the bad partial before retrying. The R conversion creates about 3.4 GB of derived arrays. Preserve the prepared repository on storage accessible to the GPU instance, not just the prep JSON.

```bash
# From directory containing the unzipped package:
git clone https://github.com/bnssaanirudh/MICoRe.git MICoRe
git -C MICoRe checkout --detach 0baee71b52cf28458704e2e13d9ed91791861646
python -m pip install numpy pandas scikit-learn h5py pytest
python prepare.py --repo MICoRe --out staged
python cpu_baselines.py --repo MICoRe --prepared staged/prepared.json --out cpu_results
```

The CPU baselines perform separate incumbent/full-history logistic and histogram gradient boosting fits, early-window metrics and hindsight headroom. Do not interpret full-history access as equivalent acquisition budget. Review the baseline output before investing GPU time. Do not run with `python -O` or modify source files/results after preparation. If source URLs have changed, update through a separately reviewed source revision, not an unverified mirror.

## 3. Optional DTU operating-mode study (before GPU billing)

Full dataset is 142.76 GB decimal / 132.96 GiB. Modes 1 and 2 alone total 47.82 GB decimal. The official files have pinned MD5 and byte counts in `dtu.py`. The optional staging command downloads only these files and the official README. The HDF5 path structure follows the published domain adaptation benchmark code (https://github.com/eddardd/tep-domain-adaptation/blob/main/benchmark/preprocessing/build_benchmark.py). No implicit download during the GPU run.

```bash
python dtu.py --root dtu_stage
```

Inspect the downloaded official `Readme.html` and HDF5 metadata. **Only if** it confirms column 0 is simulation time and columns 1–41 are the measured variables in order, the fault introduction at 30 hours and a 3-minute sampling interval, write `dtu_schema_review.json` containing `readme_sha256` (from `staged.json`), `time_column: 0`, `measured_columns: [1,2,...,41]` (all 41 integer indices), `onset_hours: 30`, `sample_minutes: 3`, `reviewed: true`. If different, revise and review the adapter first. This is a human schema gate, not a substitute for verification. The adapter checks matching magnitudes across modes before reading signals, selects the highest common magnitude from 100/75/50/25 for each IDV1–20, uses 50 prespecified numeric groups per mode, verifies sample spacing and fails if the prespecified grid is incomplete. No hidden class/seed selection based on outcomes. DTU adapters are not live-data tested here; report any failures. No transfer from Rieth to DTU is implied.

## 4. Launch on MI300X

Use the already working ROCm PyTorch build; **do not install generic torch over it**. Verify `python -c 'import torch; print(torch.__version__,torch.version.hip,torch.cuda.is_available())'`. Install only missing CPU libraries (`numpy pandas scikit-learn h5py pytest`) into the same environment. Run software tests, then the real benchmark campaign:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q test_campaign.py
bash run_amd.sh /absolute/path/MICoRe /absolute/path/staged/prepared.json /absolute/path/results_micore_amd
# Optional staged DTU:
# bash run_amd.sh /absolute/path/MICoRe /absolute/path/staged/prepared.json /absolute/path/results_micore_amd --dtu-root /absolute/path/dtu_stage --dtu-schema-review /absolute/path/dtu_schema_review.json
```

Use a fresh output directory, and a persistent attached volume. The shell launcher fails closed without ROCm/CUDA availability, captures hardware/logs, enforces a global ten-hour timeout and packages traces with hashes. The Python runner also checks a monotonic deadline at training-batch and acquisition-loop boundaries. Time is not guaranteed per job; if the limit is reached, only completed task outputs count. A CPU-only debugging option exists in Python but is not accepted by the AMD launcher. Epoch model checkpoints are saved, but automatic continuation from optimizer state is **not implemented**. Do not overwrite an interrupted campaign: preserve it and use a new run directory. An interrupted job is not completed. Set `--epochs` only before launching and log the chosen value; default 20. A successful exit does not mean all tasks ran or passed: inspect the ledger and skipped/failed entries. GPU time must be measured from logs, not estimated from these proposed settings. GPU telemetry is a startup snapshot and PyTorch peak allocated memory; not a full utilization time series.

## 5. Scientific design and outputs

See `PROTOCOL_DRAFT.md` for the prespecified exploratory design and gaps. The default run is one complete GRU acquisition campaign, physical validations and graph controls, optional DTU, stress conditions, two additional GRU seeds, MLP and TCN, then training-data-efficiency runs if time remains. The model uses causal windows and explicitly masks unobserved values. Paid observations are current-sample readings, not free complete histories, and persist only while in the window. Attempted missing readings cost one unit. Cost units are proxy units, not measured sensor economics. Forecasting is conditional estimation of unobserved current values, not intervention or future dynamics. Three-point predictive quadrature is used for an entropy comparator and decision-aware policy. Training data normalizers are fitted exclusively on training. Hypothetical predictions are not observed evidence.

`run.json` records hashes, environment and allocation; `ledger.json` tracks individual jobs; `summary.json` contains status and counts; each completed evaluation has `metrics.json` and `trace.npz`; model training records epoch loss and model weights. `paired_contrasts.json` gives descriptive matched numeric-group bootstrap contrasts (no formal inference or multiplicity-adjusted claim). Keep all errors and negative results. Before sharing, inspect archive for logs and ensure it contains no credentials. Return the `.tar.gz`, its `.sha256`, the CPU metrics/traces, staging report and a concise account of any failures. Do not send raw benchmark data or public-source archives back unnecessarily.

## 6. What this package does not claim

No live GPU run, no actual source downloads, no full real-data execution, no new model superiority, no confirmatory split freeze and no calibrated risk certificate. The synthetic-fixture tests only verify implementation behavior. HGB and logistic references are fixed/full history and not adaptive competitors. The pilot does not implement full EDDI/GSM, non-myopic lookahead, intervention-conditioned world models, the competition harness, or a deployment-ready workbench. The physical graph projection comparison uses a single training seed and old physical recordings; it needs independent physical validation. Full confirmatory calibration must justify sampling assumptions and use the reserved independent groups only after protocol freeze. The DTU source, README and files must be staged and reviewed before running. GPU capability, runtime and results cannot be verified in the current CPU-only environment.
