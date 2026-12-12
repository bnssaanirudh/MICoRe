"""Deterministic reference acquisition policies; no labels or fitted models."""
import random


class FixedOrder:
    def __init__(self, channels):
        self.channels = tuple(channels)
        if len(set(self.channels)) != len(self.channels):
            raise ValueError("policy channels must be unique")

    def reset(self):
        pass

    def choose(self, observation):
        if not set(self.channels) <= set(observation.channels):
            raise ValueError("unknown policy channel")
        return next((c for c in self.channels if c in observation.available), None)


class SeededRandom:
    def __init__(self, seed):
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("an integer seed is required")
        self.seed = seed
        self.reset()

    def reset(self):
        self._rng = random.Random(self.seed)

    def choose(self, observation):
        return self._rng.choice(observation.available) if observation.available else None


def play(replay, policy):
    """Run a full episode. The policy sees observations, never the engine or truth."""
    replay.reset()
    policy.reset()
    while True:
        observation = replay.snapshot()
        channel = policy.choose(observation)
        if channel is not None:
            if channel not in observation.available:
                raise ValueError("policy must select a feasible, unqueried channel or None")
            replay.acquire(channel)
            continue
        try:
            replay.advance()
        except StopIteration:
            return replay.audit
