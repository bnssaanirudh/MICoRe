"""Cross-fitted f0 / f1 predictions on development data (docs/protocol.md sections 2 and 3), shared by phases 3 and 5."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from micore_fuse.baselines import FAMILIES, FAMILIES_SCALED, block_f1, select
from micore_fuse.data import chambers, liuice, tep
from micore_fuse.leakage import LIUICE_INPUTS, check_inputs, train_only
from micore_fuse.splits import stream

ROOT = Path(__file__).resolve().parents[2]


def _fit_families(X0, X1, y, split, w, families):
    """Out-of-fold probabilities of f0 and f1 per model family; the primary family has the higher mean macro-F1 of f1."""
    out = {}
    for fam in families:
        l0, c0, P0, _ = select(fam, X0, y, split, w, families)
        l1, c1, P1, _ = select(fam, X1, y, split, w, families)
        assert (c0 == c1).all()
        p0, p1 = c0[P0.argmax(1)], c1[P1.argmax(1)]
        out[fam] = {"f0": l0, "f1": l1, "f0_macro_f1": block_f1(y, p0, split), "f1_macro_f1": block_f1(y, p1, split),
                    "disagreement_rate": float((p0 != p1).mean()), "classes": c0, "P0": P0, "P1": P1, "p0": p0, "p1": p1}
    return out, max(out, key=lambda f: out[f]["f1_macro_f1"])


def chambers_oof(root=ROOT):
    """Development recordings only; test recordings are never loaded. Split = 5 contiguous time blocks per recording."""
    splits = json.loads((root / "results/protocol/splits.json").read_text())["chambers"]
    dev, test = splits["development"], splits["test"]
    df = train_only(chambers.load(dev), test)  # raises if a test recording slipped in
    df = chambers.standardise(df, chambers.scaler_from_reference(test))
    split, y = chambers.time_blocks(df, 5), df["target"].to_numpy()
    fams, primary = _fit_families(df[check_inputs(chambers.S)].to_numpy(), df[check_inputs(chambers.S + chambers.G)].to_numpy(),
                                  y, split, None, FAMILIES)
    return {"df": df, "y": y, "split": split, "w": None, "families": fams, "primary": primary,
            "dev": dev, "test": test, "S": chambers.S, "G": chambers.G}


def chambers_test_oof(root=ROOT):
    """Final f0 / f1 fit on all development data, predicting the 20 held-out Causal Chambers test recordings
    (docs/protocol.md section 6; phase 6 task 6.1). The scaler, family and hyperparameters are exactly the ones
    chosen by chambers_oof on development data; nothing here is chosen from a test row."""
    o = chambers_oof(root)
    df, y, fam, primary = o["df"], o["y"], o["families"][o["primary"]], o["primary"]
    test = json.loads((root / "results/protocol/splits.json").read_text())["chambers"]["test"]
    dft = chambers.standardise(chambers.load(test), chambers.scaler_from_reference(test))
    yt, classes = dft["target"].to_numpy(), fam["classes"]
    make0 = dict(FAMILIES[primary])[fam["f0"]]
    make1 = dict(FAMILIES[primary])[fam["f1"]]
    m0 = make0().fit(df[chambers.S].to_numpy(), y)
    m1 = make1().fit(df[chambers.S + chambers.G].to_numpy(), y)
    assert list(m0.classes_) == list(classes) == list(m1.classes_)
    return {"df_test": dft, "y_test": yt, "classes": classes,
            "P0_test": m0.predict_proba(dft[chambers.S].to_numpy()),
            "P1_test": m1.predict_proba(dft[chambers.S + chambers.G].to_numpy()),
            "dev": o, "test_recordings": test}


def liuice_oof(root=ROOT):
    """All 41 recordings under the 5 locked grouped folds; per-recording equal sample weights."""
    rec = json.loads((root / "results/protocol/splits.json").read_text())["liuice"]["recordings"]
    df = pd.concat([liuice.recording_windows(r) for r in sorted(rec)], ignore_index=True)
    split = df["recording"].map({r: v["fold"] for r, v in rec.items()}).to_numpy()
    y = df["class"].to_numpy()
    check_inputs(liuice.S0 + liuice.G, LIUICE_INPUTS)
    n_win = df.groupby("recording")["recording"].transform("size").to_numpy()
    w = (1 / n_win) / (1 / n_win).mean()  # every recording carries equal total weight
    fams, primary = _fit_families(df[liuice.feature_names(liuice.S0)].to_numpy(),
                                  df[liuice.feature_names(liuice.S0 + liuice.G)].to_numpy(), y, split, w, FAMILIES_SCALED)
    return {"df": df, "y": y, "split": split, "w": w, "families": fams, "primary": primary, "rec": rec}


DEV_RUNS = range(1, 51)  # Amendment 10: development = simulationRun 1-50 of every class in the training files


def tep_folds(runs, k=5, name="tep"):
    """Run -> fold. Within each class (sorted), runs in simulationRun order are shuffled and dealt round-robin, the offset
    continuing across classes (as the LiU-ICE rule, section 3)."""
    fold, offset, rng = {}, 0, stream(name)
    by_class = {}
    for r in runs:
        by_class.setdefault(int(r.split(":")[0]), []).append(r)
    for c in sorted(by_class):
        members = sorted(by_class[c], key=lambda r: int(r.split(":")[1]))
        for i in rng.permutation(len(members)):
            fold[members[i]] = offset % k
            offset += 1
    return fold


def tep_oof():
    """Development runs only (training files, runs 1-50); the testing files are never opened here."""
    df = tep.load("training", DEV_RUNS)
    fold = tep_folds(sorted(df["run"].unique()))
    split, y = df["run"].map(fold).to_numpy(), df["class"].to_numpy()
    check_inputs(tep.S + tep.G, tep.TEP_INPUTS)
    n_win = df.groupby("run")["run"].transform("size").to_numpy()
    w = (1 / n_win) / (1 / n_win).mean()  # every run carries equal total weight
    fams, primary = _fit_families(df[liuice.feature_names(tep.S)].to_numpy(),
                                  df[liuice.feature_names(tep.S + tep.G)].to_numpy(), y, split, w, FAMILIES_SCALED)
    return {"df": df, "y": y, "split": split, "w": w, "families": fams, "primary": primary, "fold": fold}
