# MICoRe-FUSE V5 — raw-window integration and measured-benchmark campaign

**Status:** exploratory research release candidate, not a confirmatory result. This
package uses the existing FAST, Dense V2 and V3.1 files and the original pinned
MICoRe repository. It does not modify them or V3/V4 evidence. Run on the ROCm
container from `/root/MICoRe_FUSE_AMD10H_FAST`.

## Prerequisites
- Existing staged TEP, Causal Chambers, LiU-ICE and prepared.json.
- V3.1 `run.json`, `scaler.npz`, trained model.pt files and COMPLETE.json markers
  under `/root/micore_v3_1_results`. V3.1 is the source of the original order,
  normalization, and pretrained TCN/Transformer weights.
- MI300X ROCm PyTorch, numpy, scikit-learn, pandas, curl, unzip, tar, flock.
- Optional hydraulic dataset: official UCI 73.1 MB ZIP, staged independently.
  No DTU dependency. No fake data or substituted dataset in full campaign.

## Launch
```
cd /root/MICoRe_FUSE_AMD10H_FAST
unzip -t /root/MICoRe_FUSE_V5_MEGA.zip
unzip -o /root/MICoRe_FUSE_V5_MEGA.zip
python test_v5.py
nohup bash stage_v5_hydraulic.sh >/root/micore_v5_hydraulic.log 2>&1 </dev/null &
nohup bash run_v5.sh 6 >/root/micore_v5_launch.log 2>&1 </dev/null &
echo $! >/root/micore_v5.pid
tail -f /root/micore_v5_launch.log
```
Use 6 only if that many GPU hours are affordable. This is a wall-clock ceiling,
not a runtime forecast. The launcher additionally hashes and packages results
after Python ends; that packaging can take time. `Ctrl+C` exits `tail`, not the
nohup campaign. Do not run simultaneous campaigns.

## Experimental design
1. Reuse 18 V3.1 checkpoints: TCN and Transformer at 8/16 free sensors; TCN at
   24/33; three seeds each. No-memory baseline reproduces raw backbone outputs.
2. Train 18 zero-initialized residual recurrent memory adapters (frozen
   backbone), then 18 corruption-aware fine-tuned hybrids. Memory consumes the
   prior acquired value, age and seen flag plus causal raw-window features.
   A separate conditional Gaussian head receives detached diagnostic features.
3. Three independently trained 52-channel raw full-information reference
   models. Auxiliary detection and conditional forecast heads are included.
4. All original 2,100 fitting episodes, reconstructed from 203,700 overlapping
   causal 20-sample windows into 1,050,000 raw time rows. Fit 201–300, gate
   301–325 (training file), development 326–350 (testing file). Protected
   numeric IDs 351–500 are not used for model fitting or evaluation; the
   dataset integrity scan reads source-file metadata and hashes. Gate and
   development contain 525 episodes each. Cross-fault seed independence is
   unresolved. The longer development sequence extends from sample 141 to
   sample 960, 161 checkpoints (40 h post-onset), rather than 49 (12 h).
5. Fixed/rotating, random, entropy and decision-aware query policies. Core
   budget 0/5, early and uniform acquisition; raw noise, random dropout,
   whole-channel outage and drift. Costs include failed acquisitions.
6. Two-query same-checkpoint conditional planner: first shortlist three
   channels, integrate 3 Gaussian first-measurement outcomes; recompute
   conditional predictions for a second purchase among remaining shortlist
   candidates. Second actual purchase is selected after observing first.
   Equal-cost controls use exactly the same paired schedule; 4 and 10 budgets,
   three nested/alternative free-sensor subsets, long-horizon comparisons.
   This is an approximate same-checkpoint two-query tree, not planning over
   future checkpoints or an exhaustive optimal policy.
7. Gate-selected alarm threshold (sensitivity minus nominal false alarm)
   and revision rule (minimize harmful revisions within 1 percentage point
   of unrestricted gate trajectory accuracy). No risk certificate.
8. Measured Causal Chambers and LiU-ICE: same pinned adapters, additional
   restrictive observation regimes, 0/1/2 query budgets, same-cost baselines,
   independent full-sensor models, noise/dropout. Chambers graph GRU uses
   signature-derived adjacency projection compared with shuffled and self-only
   graphs. This is NOT a validated physical dynamical model. Physical replay
   is window-local and models measurement acquisition, not physical intervention.
9. Optional hydraulic: 2,205 measured 60-second test-rig cycles; use 14 actual
   sensor channels, exclude virtual efficiency/power signals CE/CP/SE. Resample
   each raw series to 60 one-second mean bins. Four separate component targets:
   cooler, valve, pump and accumulator. Hold out entire contiguous condition
   blocks, deterministic split requiring train/test class coverage, no
   optimization on held-out performance. Blocks may still be dependent;
   new exploratory physical benchmark, not a confirmatory external trial.
   Source: Helwig, Pignanelli and Schütze (2015), UCI, DOI
   10.24432/C5CW21, CC BY 4.0. Official URL:
   https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems
   Download CRC checked, local SHA recorded; published SHA not available here.
   If not staged when physical phase begins, the inventory says not_staged.
   After staging finishes, rerunning the launcher with the same configuration
   reuses completed jobs and adds hydraulic tasks. No second run concurrently.

## Evidence and safety
- Time-bounded, GPU-only, no silent CPU fallback. 15 adapter/full epochs;
  30 physical-model epochs. All local checks use small synthetic fixtures
  only as software tests. GPU/real-data training remains unverified.
- Complete jobs are checksum-verified on resume. Interrupted job restarts;
  no optimizer-state mid-epoch resume. Source checkpoints, prepared
  manifest and scripts are fingerprinted. New output `/root/micore_v5_results`.
- Core expected 1,206 TEP jobs; with both staged physical datasets about
  1,482 jobs; with hydraulic all four target grids about 1,818 jobs.
  These are planned counts, not completed jobs. Optional data/adapter failure
  or wall-clock cutoff can reduce coverage; inspect physical_inventory.json.
- Compact metric archive and sha256: `/root/micore_v5_metrics.tar.gz*`.
  Full predictions, actions, per-group labels, detector traces, model
  checkpoints and checksum manifests stay under the results directory.
- No claim of improvement until paired comparisons, actual costs, noise
  robustness and detector trade-offs are assessed. TEP is simulated,
  Causal Chambers/LiU-ICE/hydraulic are measured physical benchmarks.
- This is not the final frozen independent confirmation or a formal
  risk-certified industrial monitoring system. Physical graph ablation
  does not establish causal physics, and lookahead does not forecast an
  entire multi-step future trajectory. V3.1 and V4 results remain preserved.
