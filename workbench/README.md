# Diagnostic workbench — initial offline implementation

From the repository root, install the project and optional workbench dependency:
```sh
python -m pip install -e ".[workbench]"
streamlit run workbench/app.py
```
The frozen-evidence tab reads existing source-traced CSVs. The replay tab requires
manifest-verified Chambers raw data, restricts recording IDs to the frozen
development allowlist, and displays only revealed sensor values. Costs are
proxy units. No new model, operational control, or safety guarantee is implied.
After downloading the Chambers source, run `python workbench/smoke_check.py`
with the same optional workbench dependencies. This is a Streamlit AppTest,
not a browser or deployment test. The frozen tables, development allowlist,
masking, paid sensor query, end of episode, reset, and value-free audit
were exercised on the SHA-256-verified public Chambers development release.
The read-only replay works from a GitHub archive; no Git metadata is required
to verify the source dataset. Scientific experiment runners still record full
Git/protocol provenance. Task 10.9 remains in progress; no learned diagnostic
has been implemented in the workbench.

The third tab runs learned diagnostic replay on generated development fixtures
only, with fixed/random/entropy/forecast-utility choice, query costs, revision
threshold, actual decisions, and explicit synthetic-only labeling. Run
`PYTHONPATH=src python workbench/fixture_smoke.py` for UI contract checks.
Real TEP acquisition/model results remain unavailable pending a qualified cohort.
