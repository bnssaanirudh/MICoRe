import importlib.util
from pathlib import Path
import pytest
spec=importlib.util.spec_from_file_location("adapter",Path(__file__).resolve().parents[1]/"competition/diagnosis_system.py")
adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter)

def config():
    return {"schema":["a","b"],"mean":[0,0],"scale":[1,1],
            "weights":[[2,0],[-2,0],[0,0],[0,0],[0,0],[0,0]],
            "bias":[0,0,0,0,0,0],"threshold":.5,
            "class_order":["nominal","f_pic","f_pim","f_waf","f_iml","f_x"]}

def test_contract_reset_and_probabilities():
    d=adapter.DiagnosisSystem(config())
    d.Initialization()
    flag,w=d.Input({"a":4,"b":0});assert flag==0 and sum(w)==0 and len(w)==5
    flag,w=d.Input({"a":-4,"b":0});assert flag==1 and sum(w)==pytest.approx(1) and w[0]>.9
    d.Initialization();assert d.Input({"a":4,"b":0})[0]==0

def test_no_model_or_bad_schema_fail_closed():
    with pytest.raises(ValueError):adapter.DiagnosisSystem(None)
    d=adapter.DiagnosisSystem(config());d.Initialization()
    with pytest.raises(ValueError):d.Input({"a":1,"fault":2})
    with pytest.raises(ValueError):d.Input({"a":float("nan"),"b":2})
