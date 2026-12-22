"""Actual Streamlit AppTest for the separate learned fixture demo."""
from pathlib import Path
from streamlit.testing.v1 import AppTest
app=AppTest.from_file(str(Path(__file__).with_name("app.py")),default_timeout=60).run()
assert not app.exception
next(b for b in app.button if b.label=="Run learned fixture replay").click().run()
assert not app.exception, [x.value for x in app.exception]
assert any(m.label=="Fixture accuracy" for m in app.metric)
assert any(m.label=="Harmful revisions" for m in app.metric)
print("PASS: frozen evidence and learned fixture demo")
