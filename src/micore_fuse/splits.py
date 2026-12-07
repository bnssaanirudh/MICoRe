"""Recording-level splits fixed by docs/protocol.md."""
import re
import zlib
from collections import defaultdict

import numpy as np

MASTER_SEED = 20261207
ORDER = {"weak": 0, "mid": 1, "strong": 2}


def stream(name, attempt=0):
    """Named random stream derived from the master seed."""
    return np.random.default_rng(np.random.SeedSequence(MASTER_SEED, spawn_key=(zlib.crc32(name.encode()), attempt)))


def chambers_split(experiments):
    """Development / test recordings from experiment names like 'osr_angle_1_mid'.

    Targets with at least two strengths are kept; the strongest strength of each is test.
    """
    by_target = defaultdict(list)
    for name in experiments:
        if name == "reference":
            continue
        target, strength = name.rsplit("_", 1)
        by_target[target].append((ORDER[strength], name))
    dev, test = [], []
    for target, runs in sorted(by_target.items()):
        if len(runs) < 2:
            continue
        runs.sort()
        test.append(runs[-1][1])
        dev += [n for _, n in runs[:-1]]
    return sorted(dev), sorted(test)


def liuice_class(name):
    m = re.match(r"(?:wltp|ftp75city2)_(NF(?:_2)?|f_[a-z]+)", name)
    return "nominal" if m.group(1).startswith("NF") else m.group(1)


def liuice_folds(recordings, k=5, name="liuice_folds"):
    """Within each class order by name, shuffle, deal round-robin continuing the offset across classes.
    Redraw with the next attempt until every training set holds every class."""
    classes = sorted({liuice_class(r) for r in recordings})
    for attempt in range(1000):
        rng, fold, offset = stream(name, attempt), {}, 0
        for c in classes:
            members = sorted(r for r in recordings if liuice_class(r) == c)
            for r in (members[i] for i in rng.permutation(len(members))):
                fold[r] = offset % k
                offset += 1
        if all({liuice_class(r) for r in recordings if fold[r] != f} == set(classes) for f in range(k)):
            return fold
    raise RuntimeError("no valid fold assignment found")


def pair_folds(strata, k=5, name="pair_folds"):
    """Fold per unordered pair. strata maps pair -> stratum label; each stratum is shuffled and dealt round-robin."""
    rng, fold, offset = stream(name), {}, 0
    for s in sorted(set(strata.values())):
        members = sorted(p for p, v in strata.items() if v == s)
        for i in rng.permutation(len(members)):
            fold[members[i]] = offset % k
            offset += 1
    return fold
