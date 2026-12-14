# MICoRe-FUSE V4 — persistent evidence and robust acquisition (exploratory)

Requires the existing FAST and Dense V2 modules, prepared manifest, TEP conversion,
and AMD ROCm Python environment. No extra data download or pip installation.
Do not resume DTU or run concurrently with V3.1.

## Execution
Inside /root/MICoRe_FUSE_AMD10H_FAST:
    unzip -t /root/MICoRe_FUSE_V4.zip
    unzip -o /root/MICoRe_FUSE_V4.zip
    python test_v4.py
    nohup bash run_v4.sh 5.5 > /root/micore_v4_launch.log 2>&1 < /dev/null &
    echo $! > /root/micore_v4.pid
    tail -f /root/micore_v4_launch.log

5.5 is a wall-clock ceiling for Python, not a runtime prediction. Packaging is
outside that limit. Time-limited execution returns 124. Resume with the same
command/environment after inspecting the ledger. Completed jobs are verified
by SHA-256 before reuse; interrupted training restarts that job. Never delete
earlier campaign results. A nonzero exit or missing summary is not completion.

## Design
- Exact Dense V2 FIT/GATE/DEV restrictions: 201–300 training, 301–325 gate,
  326–350 testing-file development. IDs 1–200 and 351–500 excluded.
- 2,100 fit episodes, 203,700 windows, 525 gate and 525 dev episodes expected.
  These are repeated measurements, NOT independent samples. Training and
  testing file fault onsets differ; alignment remains retrospective.
- Three training seeds; three predeclared nested permutations of original
  33 free sensor indices. 8/16 sensors get all three subsets; 24/33 anchor
  subset only (33 free is identical across permutations).
- Four models per seed, 20 epochs each: reset-state robust control, persistent
  robust model, persistent clean model, separately trained full-information
  model. Full reference sees all 52 current readings and rolling means.
- Each checkpoint uses current readings and a causal 20-sample rolling mean
  for free sensors. Paid sensors reveal exactly one scalar at purchase time.
  Persistent model retains previous paid value and age plus a recurrent state.
  Reset-state control uses the same free features, no persistent paid memory.
  This is a new checkpoint representation, not a direct raw-window V3 model.
- Conditional diagonal Gaussian for missing current readings and next checkpoint
  current/mean features. Three-point quadrature for current sensor candidates.
  Lookahead compares immediate and next-checkpoint predicted confidence
  against no-query evolution. Next free features are predicted means; no
  second query or full planning tree is simulated. Not a POMDP optimal policy.
- Fixed, random, entropy, immediate decision and lookahead policies use the
  same model and uniform cost; early schedules and joint trigger experiments
  separated. Failed acquisition attempts charged. Joint threshold selected
  on gate only using mean accuracy minus 0.002 per query; actual costs reported.
- Corruption training and paired stress replay perturb checkpoint current and
  mean features, not raw sensor waveforms. Results not directly comparable
  numerically to V3 raw corruptions. Random streams shared across policies.
- Hierarchical detection head and empirical stability/threshold revision
  comparisons. Gate-only revision selection minimizes harmful revisions
  subject to at most 1 pp trajectory-accuracy loss on gate. No risk certificate.
- Gate-only conditional expansion of expensive budget grids. Core grid and
  subset/stress ablations precede optional expansion. No reserved data accessed.
- Per-numeric-group paired descriptive bootstrap for matched-cost lookahead
  vs entropy. Shared groups and seeds, cross-fault independence unresolved.
- No physical graph, independent dataset, genuine multi-query rollout, formal
  guarantee or deployment readiness claim in this release.

## Results
/root/micore_v4_results/ contains models, traces, metrics, run metadata, job ledger,
per-job integrity markers, paired exploratory results and summary.json.
Compact /root/micore_v4_metrics.tar.gz and .sha256 are created by launcher after
Python exits. Full traces stay in place; preserve before deleting droplet.
A completed run must show finished_scheduled_jobs, no unresolved failures and
exit code 0. Confirm scientific outcomes from results; passing software tests
does not prove improvement over entropy.

## Tests
Local CPU executed test_v4.py: training, full reference, local/recurrent batch
vs step parity, prior-paid memory, all policies, budget/cost, future invariance,
unpaid-hidden-value invariance, stress reproducibility. Run it again on the
server. Full real-data/ROCm execution not yet performed.
