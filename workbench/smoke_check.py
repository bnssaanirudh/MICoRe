"""Run with python workbench/smoke_check.py after verifying the Chambers release."""
import json
from pathlib import Path
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]

a=AppTest.from_file(str(ROOT / "workbench/app.py"), default_timeout=25).run()
allow=json.loads((ROOT / "results/protocol/splits.json").read_text())["chambers"]["development"]
assert not a.exception and len(a.dataframe)==4 and a.selectbox[0].options==allow

def click(label):
    next(b for b in a.button if b.label==label).click().run()
    assert not a.exception, [e.value for e in a.exception]

def metric(label):
    return next(m.value for m in a.metric if m.label==label)

a.number_input[0].set_value(1).run()
a.number_input[1].set_value(2).run()
click("Load / reset replay")
assert not a.error, [e.value for e in a.error]
assert float(metric("Remaining budget"))==1
t0=metric("Current timestamp")
assert a.dataframe[-2].value.loc[~a.dataframe[-2].value.revealed, "value"].isna().all()
click("Acquire current reading")
assert float(metric("Remaining budget"))==0
audit=a.dataframe[-1].value
assert "value" not in audit.columns and audit.charged_cost.sum()==1
click("Advance one sample")
assert metric("Current timestamp")!=t0
click("Advance one sample")
assert any(e.value=="End of episode." for e in a.info)
click("Load / reset replay")
assert float(metric("Remaining budget"))==1 and metric("Current timestamp")==t0
print(f"PASS: four frozen tables, {len(allow)} locked development entries, masked hidden sensors, " 
      "paid query, capped budget, cursor end, reset, and value-free audit.")
