"""Do TEP runs that share a simulationRun number share a random seed?

Fingerprints the first 10 samples (all 52 signals, before any fault onset) of every
(faultNumber, simulationRun) in each Rieth et al. (2017) file. Identical prefixes mean
an identical noise realisation, so those runs are not independent units.
Read-only: no model, threshold or result is touched.
"""
import collections
import hashlib
import json
from pathlib import Path

import numpy as np

from micore_fuse.data.tep import _open
from micore_fuse.provenance import provenance

K = 10  # pre-fault samples fingerprinted (onset is sample 20 training, 160 testing)


def prefixes(name, T):
    X, _ = _open(name)
    out = {}
    for st in range(0, X.shape[1], T):
        assert X[2, st] == 1 and X[2, st + K - 1] == K
        out[(int(X[0, st]), int(X[1, st]))] = np.asarray(X[3:, st:st + K])
    return out


def main():
    res = {"provenance": provenance("tep_rieth2017"), "prefix_samples": K}
    first = {}
    for split, T in (("Training", 500), ("Testing", 960)):
        P = prefixes(f"TEP_Faulty_{split}", T) | prefixes(f"TEP_FaultFree_{split}", T)
        groups = collections.defaultdict(list)
        for k, x in P.items():
            groups[hashlib.sha1(x.tobytes()).hexdigest()].append(k)
        res[split.lower()] = {
            "units": len(P),
            "distinct_prefixes": len(groups),
            "group_sizes": dict(collections.Counter(len(v) for v in groups.values())),
            "every_group_is_one_simulationRun": all(len({r for _, r in v}) == 1 for v in groups.values()),
        }
        first[split] = P[(0, 1)]
    # training and testing seeds: nearest testing prefix to training run 1
    T = prefixes("TEP_FaultFree_Testing", 960)
    res["min_distance_training_run1_to_any_testing_run"] = min(float(np.abs(x - first["Training"]).max()) for x in T.values())
    dest = Path(__file__).resolve().parents[1] / "results/tep/seed_audit.json"
    dest.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "provenance"}, indent=1))


if __name__ == "__main__":
    main()
