"""Guards that keep held-out recordings, held-out pairs and forbidden inputs out of every fit (docs/protocol.md sections 1, 3, 4, 9)."""
import numpy as np

S = ["ir_1", "ir_2", "ir_3", "vis_1", "vis_2", "vis_3"]
G = ["angle_1", "angle_2", "current"]
# Everything outside these whitelists (timestamp, counter, config, flag, intervention, actuator settings,
# targets, file or run ids, magnitudes, onset times, time) is forbidden as a model input.
CHAMBERS_INPUTS = frozenset(S + G)
LIUICE_INPUTS = frozenset([  # CSV names, mapping in D-020
    "Intercooler_pressure", "intercooler_temperature", "intake_manifold_pressure", "air_mass_flow", "engine_speed",
    "throttle_position", "wastegate_position", "injected_fuel_mass", "ambient_pressure", "ambient_temperature",
])


def check_inputs(columns, allowed=CHAMBERS_INPUTS):
    """Raise if any model input is outside the benchmark's sensor whitelist."""
    bad = sorted(set(columns) - allowed)
    if bad:
        raise ValueError(f"forbidden model inputs: {bad}")
    return list(columns)


def train_only(df, test_recordings, col="recording"):
    """Rows for any fit (scaler, classifier, descriptors, tuning, threshold); raises if a test recording is present."""
    leaked = sorted(set(df[col]) & set(test_recordings))
    if leaked:
        raise ValueError(f"test recordings in a fit: {leaked}")
    return df


def standardiser(df, test_recordings):
    """(mean, std) of S∪G from training rows only."""
    X = train_only(df, test_recordings)[S + G]
    return X.mean().to_numpy(), X.std(ddof=0).replace(0, 1).to_numpy()


def drop_pairs(events, held_pairs):
    """Remove events of held-out pairs in both directions. events has integer-or-str columns i, j."""
    held = {frozenset(p) for p in held_pairs}
    keep = [frozenset((a, b)) not in held for a, b in zip(events["i"], events["j"])]
    return events[np.asarray(keep)]


def label_window(start, end, onset):
    """'pre' (nominal, still belongs to its recording), 'fault', or None (dropped) for a window [start, end] in seconds.

    Protocol section 3: pre if end <= onset; fault if start >= onset + 15 (WLTP: 135 s with the nominal 120 s onset);
    windows in between are dropped. Pass onset=120 for WLTP.
    """
    if end <= onset:
        return "pre"
    if start >= onset + 15:
        return "fault"
    return None
