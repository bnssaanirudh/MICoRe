# TEP extension readiness — candidate only, 13 December 2026

The prior study D-043/D-044 used training IDs 1–50, testing IDs 1–100 (test)
and 101–200 (calibration) for each included class. Source-qualified run keys
must not be confused with the numeric identifiers alone. Until seed identity
across classes and sources is established, exclude IDs 1–200 globally and
group all classes sharing a numeric ID together. A conservative candidate
register uses training IDs 201–350 (train), 351–400 (development), testing
IDs 401–450 (calibration), 451–500 (test). These are candidate ranges, not
verified independent samples or an approved split freeze. Do not fit models.

The 2021 extended TEP dataset paper describes the Rieth release as using
500 simulations and non-overlapping random seeds:
https://www.sciencedirect.com/science/article/pii/S0098135421000594 .
This is corroboration, not first-party revalidation of the release, seed
mapping or cross-class dependence. Obtain the Dataverse release documentation
and inventory all run IDs and sample ranges without inspecting signal values.

Run:
```sh
python experiments/fetch_data.py tep_rieth2017
Rscript experiments/convert_tep.R
python -m micore_fuse.acquisition.tep_readiness
python -m pytest tests/test_tep_readiness.py
```

The readiness tool checks raw hashes and converted file metadata/size, but
does not prove converted values correspond to the source, run identities
are independent, or prior local experiments never exposed these runs.
Complete those checks and commit a separate protocol before fitting.
No data download or tests were executed in the 13 December connector session.
