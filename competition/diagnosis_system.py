"""Provisional SafeProcess interface; official harness validation remains open.

A reviewed model must be trained/exported separately on authorised training data.
No dummy predictions or blind-harness result is claimed.
"""
import math
import json
import os
from pathlib import Path

CLASS_ORDER=["nominal","f_pic","f_pim","f_waf","f_iml","f_x"]

class DiagnosisSystem:
    def __init__(self, model=None):
        if model is None:
            location=os.environ.get("MICORE_COMPETITION_MODEL")
            if not location:raise ValueError("reviewed model config required")
            model=json.loads(Path(location).read_text())
        if model.get("class_order")!=CLASS_ORDER:raise ValueError("invalid class order")
        self.schema=tuple(model["schema"]); n=len(self.schema)
        self.mean=tuple(model["mean"]);self.scale=tuple(model["scale"])
        self.weights=tuple(tuple(v) for v in model["weights"]);self.bias=tuple(model["bias"])
        self.threshold=float(model["threshold"])
        if not n or len(set(self.schema))!=n or len(self.mean)!=n or len(self.scale)!=n:
            raise ValueError("invalid feature schema")
        if len(self.weights)!=6 or len(self.bias)!=6 or any(len(w)!=n for w in self.weights):
            raise ValueError("invalid classifier shape")
        if not all(math.isfinite(v) for v in (*self.mean,*self.scale,*self.bias,
                 *(v for w in self.weights for v in w))) or min(self.scale)<=0 or not 0<self.threshold<1:
            raise ValueError("invalid model parameters")
        self.Initialization()

    def Initialization(self):
        self.samples=0

    def Input(self,sample):
        if not isinstance(sample,dict) or set(sample)!=set(self.schema):
            raise ValueError("sample must match reviewed sensor schema")
        x=[(float(sample[s])-m)/d for s,m,d in zip(self.schema,self.mean,self.scale)]
        if not all(math.isfinite(v) for v in x):raise ValueError("nonfinite observation")
        logits=[sum(a*b for a,b in zip(x,w))+b for w,b in zip(self.weights,self.bias)]
        maxlog=max(logits); e=[math.exp(v-maxlog) for v in logits]; denom=sum(e)
        self.samples+=1
        if 1-e[0]/denom<self.threshold:return 0,[0.]*5
        fault_total=sum(e[1:])
        if not fault_total:raise ValueError("no finite fault posterior")
        return 1,[v/fault_total for v in e[1:]]
