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
The application has not yet been launched or browser-tested on this branch.
Task 10.9 remains in progress; learned diagnosis and failure-path tests remain.
