# MICoRe-FUSE V3.1 — audited exploratory campaign
Supersedes V3. Install beside existing FAST campaign and Dense V2 modules.
Run `python test_v3_1.py` from that directory; then `bash run_v3_1.sh 3`.
No data downloads. Output `/root/micore_v3_1_results`, separate from all earlier runs.
The original V3 and V3.1 share a lock. Do not launch concurrently. Rerun the same
command to resume; completed jobs have per-job SHA256 integrity checks. Failed or
interrupted jobs restart, not optimizer resume. If configuration changes, use
a clean output directory (do not overwrite previous evidence). Python deadline
is per invocation; archiving takes extra time. Exit 124 means time ceiling reached.

Changes from V3:
* Front-loaded early schedule: first nonzero budget query at +15 minutes; budget
  spent by +120 minutes. The uniform schedule is unchanged.
* Fixed acquisition rotates channels by accumulated query count. The original
  repeat-first fixed baseline is retained as an additional Phase A control.
* Separate policy and corruption random streams for comparable stress conditions.
* Gate-only pointwise hindsight audit: free-only vs optional one actual current
  reading, all-current and all-history information regimes. This is exhaustive
  across available individual sensors at each independent early checkpoint,
  not a sequential policy upper bound.
* Preserve 8 and 33 free sensor settings as anchor controls; select extra
  settings using gate-only headroom. Greedy hindsight can never alone exclude
  the anchor settings. Costs and nominal-only false-alarm trajectories logged.
* Resume verifies completed job files, records software/GPU/config provenance,
  and exports compact metrics with its own checksum manifest.

Scientific limitations: all runs exploratory, same 25 development numeric
groups, cross-fault group independence unresolved; no reserved groups used.
Early/uniform schedules are aligned to known onset in retrospective benchmark
replay, not deployable fault-onset detectors. Trigger schedule may use less
budget; compare reported realized costs, not just caps. Paid query reveals one
current scalar (attempts are charged even when unavailable). Fixed rotating
order is a control, not an optimized static sensor set. Gaussian predictor
coverage on selected queries is selection-biased, not calibration certification.
Decision score uses predicted confidence, not guaranteed expected correctness.
Hierarchical detection shares a backbone and is not a separately trained
standalone alarm system. Stability thresholds are exploratory. V3.1 does not
implement multi-step planning, physical dynamics, DTU, or formal confirmation.
Local software tests use synthetic inputs, not real-data AMD benchmarks.
