"""Deterministic CPU features of revealed causal history, without fitting or labels."""
import numpy as np

from .replay import Observation

FIELDS = ('current_value', 'current_revealed', 'current_available', 'any_available',
          'last_value', 'age', 'mean', 'std', 'slope', 'revealed_fraction', 'available_fraction')


def feature_names(channels):
    """Ordered schema; units and train-only scaling belong to the later model protocol."""
    channels = tuple(channels)
    if not channels or any(not isinstance(c, str) or not c.strip() for c in channels) or len(set(channels)) != len(channels):
        raise ValueError('nonempty unique channel names required')
    return tuple(f'{c}.{field}' for c in channels for field in FIELDS)


def masked_features(observation, *, window=64):
    """Use at most the last `window` frames. Query failure differs from an unqueried channel.

    Zero fills unavailable numeric features alongside explicit availability masks.
    `last_value` is a stale measurement when age > 0, never a current observation.
    `revealed_fraction` counts attempted/free reveals, including missing readings;
    `available_fraction` counts reveals with actual values. No extrapolation occurs.
    """
    if not isinstance(observation, Observation) or not observation.history:
        raise ValueError('a nonempty replay Observation is required')
    if type(window) is not int or window < 1:
        raise ValueError('window must be a positive integer')
    feature_names(observation.channels)
    frames = observation.history[-window:]
    n = len(observation.channels)
    if any(len(f.values) != n or len(f.revealed) != n for f in frames):
        raise ValueError('frame dimensions disagree with channels')
    times = np.asarray([f.time for f in frames], dtype=float)
    if not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        raise ValueError('finite strictly increasing times required')
    out = []
    for i in range(n):
        revealed = [f.revealed[i] for f in frames]
        if any(type(v) is not bool for v in revealed):
            raise ValueError('reveal mask must contain booleans')
        observed = [j for j, f in enumerate(frames) if revealed[j] and f.values[i] is not None]
        values = np.asarray([frames[j].values[i] for j in observed], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError('revealed values must be finite')
        current = bool(observed and observed[-1] == len(frames) - 1)
        if observed:
            t = times[observed] - times[observed[0]]
            centered = t - t.mean()
            denominator = float(centered @ centered)
            slope = float(centered @ (values - values.mean()) / denominator) if denominator else 0.0
            last, age, mean, std = values[-1], times[-1] - times[observed[-1]], values.mean(), values.std()
        else:
            last = age = mean = std = slope = 0.0
        out.extend((values[-1] if current else 0.0, float(revealed[-1]), float(current),
                    float(bool(observed)), last, age, mean, std, slope,
                    sum(revealed) / len(frames), len(observed) / len(frames)))
    result = np.asarray(out, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError('feature overflow')
    return result
