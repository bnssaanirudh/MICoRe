# TEP extension readiness — candidate only, 13 December 2026

> **20 Dec update:** historical branch note. D-050/D-051 supersede the 1,800-independent-run certificate. The candidate acquisition split is withdrawn (including protected AMD IDs 451–500); see [qualification plan](../docs/qualification_2026-12-20.md). No new cohort is approved.

D-043/D-044 used training IDs 1–50 and testing IDs 1–100 (test) and
101–200 (calibration) for each eligible class. Continue to exclude IDs 1–200
globally. Group fault classes sharing a numeric ID together until the exact
random states and their cross-fault relationships are known. The candidate
register is training IDs 201–350 for training, 351–400 for development,
and testing IDs 401–450 for calibration and 451–500 for test. These are
300 distinct numeric groups, not 5,400 independent episodes.

## Verified source and tooling

The [Harvard Dataverse V1 record](https://doi.org/10.7910/DVN/6C3JR1) states
that random generator states differ across the 500 run numbers and that seeds
do not overlap between source training and testing files. It does not supply
a seed-to-row crosswalk or establish independence of fault classes that share
a numeric ID. All four published IDs, filenames, sizes and MD5 checksums
matched the committed manifest via the [Dataverse metadata API](https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId=doi:10.7910/DVN/6C3JR1).
This is release metadata verification, not hashing of local raw files.

The readiness tool now verifies the exact fault/run/sample grid in each
checksum-verified local conversion. It reads only those three columns
and rejects duplicate, missing, noninteger and out-of-range keys. The
documented grid has fault 0 in each fault-free file and faults 1–20 in each
faulty file, run IDs 1–500, and samples 1–500 (training) or 1–960 (testing).
Full-size **synthetic metadata fixtures** exercised all 15,330,000 keys across
the four shapes. This verifies the checker, not the real dataset. It cannot
detect reuse of a seed under different keys or prove conversion correctness.

## Reproduction and remaining gate

After restoring the source files and verified local conversion, run
`python -m micore_fuse.acquisition.tep_readiness` and
`python -m pytest tests/test_tep_readiness.py`. The fetch/conversion tools are
`python experiments/fetch_data.py tep_rieth2017` and
`Rscript experiments/convert_tep.R`. Compare fetched bytes to the **committed**
manifest; do not silently replace that pin with a newly generated manifest.

This session exercised the missing-file branch, not the actual TEP grid:
the raw and converted files were absent. The runner returns candidate-only
status even when local checks pass. Before any fit, verify the real grid and
conversion provenance, audit prior usage and cross-fault seed dependence,
and commit the follow-on protocol and frozen split. No new training run,
risk certificate or paper claim follows from this check.

## Calibration feasibility found on 13 December

Conservative grouping yields only 50 candidate calibration groups, not 900
independent fault episodes. Even assuming those 50 groups are independent and
representative, the packet's Bonferroni illustration cannot certify a 5% harmful
episode target at 95% confidence with zero harms: one policy requires 59 groups,
ten policies require 104. The best-case zero-event upper bounds at n=50 are
5.82% and 10.05%, respectively. Errors increase sample needs. This does not
apply a new test to the old fixed-sequence TEP study. Resolve the split allocation
and policy family before freeze; the current candidate is not silently changed.
`python tools/check_extension_readiness.py` reports the missing-data gate and
this planning calculation, and exits 2 while the protocol remains unfrozen.
