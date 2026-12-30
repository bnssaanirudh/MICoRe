"""Read-only sensitivity analyses from frozen aggregates and split metadata.

No training, raw records, new threshold fitting, or modifications of results.
"""
import json
import math
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    held = json.loads((ROOT / "results/phase6/test_chambers_heldout.json").read_text())["chambers_test_heldout"]
    gates = held["gates"]
    for beta in (1, 2, 5):
        for name in ("B1", "B3", "G1+", "G3"):
            v = gates[name][f"beta={beta}"]
            assert math.isclose(v["utility"], (v["corrections_accepted"] - beta * v["flips_accepted"]) / 20_000, abs_tol=1e-12)
            print(f"beta={beta}, {name}: U={v['utility']:.5f}; C={v['corrections_accepted']}; H={v['flips_accepted']}")
    for a, b in (("G3", "G1+"), ("G3", "B3")):
        d = np.array(gates[a]["per_recording_utility"]) - np.array(gates[b]["per_recording_utility"])
        loo = (d.sum() - d) / (len(d) - 1)
        assert np.isclose(d.mean(), held["contrasts_beta2"][f"{a}-{b}"]["mean"])
        print(f"{a}-{b}: +/−/tie={(d > 1e-10).sum()}/{(d < -1e-10).sum()}/{(abs(d) <= 1e-10).sum()}; fixed-allocation deletion range [{loo.min():.8f}, {loo.max():.8f}]")
    # Reconstruct the documented class-stratified fold allocation using only administrative IDs.
    # Matches pipeline.tep_folds: 18 classes, 50 runs in each class, continued round-robin offset (50 divisible by 5).
    rng = np.random.default_rng(np.random.SeedSequence(20261207, spawn_key=(zlib.crc32(b"tep"), 0)))
    allocation = np.stack([np.argsort(rng.permutation(50)) % 5 for _ in range(18)])
    counts = np.array([len(set(allocation[:, j])) for j in range(50)])
    assert (counts >= 4).all() and (counts == 5).sum() == 45
    print("TEP development: 45/50 seed groups span all 5 folds; 5/50 span 4 folds.")
    g = json.loads((ROOT / "results/tep/seed_ltt.json").read_text())["gates"]["G1+"]
    for alpha in (.10, .05, .02):
        p = g[f"alpha={alpha:g}"]["p_values"]
        strict = next((i for i, v in enumerate(p) if v > .10 / 3), len(p)) / 20
        print(f"alpha={alpha}: nominal threshold share at delta/3 = {strict:.2f} (exploratory; no test metrics)")
    # At zero loss, the KL arm equals (1-alpha)^n and is smaller than the e-scaled binomial arm.
    # The implemented p-value is nondecreasing in observed mean loss.
    p0 = (1 - .02) ** 100
    n_min = math.ceil(math.log(.10) / math.log(1 - .02))
    assert p0 > .10 and n_min == 114 and (1 - .02) ** n_min <= .10
    print(f"2%: minimum attainable p at n=100 = {p0:.8f}; zero-loss minimum n = {n_min}")
    print("PASS: aggregate sensitivity and administrative split checks; no new model or test threshold.")
if __name__ == "__main__":
    main()
