"""Causal observation boundary and per-episode query accounting."""
from dataclasses import dataclass
from decimal import Decimal
import math
from numbers import Real


def _number(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError("expected a finite number")
    return float(value)


@dataclass(frozen=True)
class Episode:
    """Engine-owned sensor stream. Labels/identifiers must be kept separately."""
    times: tuple[float, ...]
    channels: tuple[str, ...]
    values: tuple[tuple[float | None, ...], ...]

    def __post_init__(self):
        times, channels = tuple(_number(t) for t in self.times), tuple(self.channels)
        forbidden = {"faultnumber", "simulationrun", "class", "target", "timestamp", "time", "sample",
                     "recording", "run", "runid", "label", "labels", "onset", "episodeid"}
        if not times or not channels or any(b <= a for a, b in zip(times, times[1:])):
            raise ValueError("nonempty episode and strictly increasing times required")
        if any(not isinstance(c, str) or not c.strip() for c in channels) or len(set(channels)) != len(channels):
            raise ValueError("channel names must be nonempty and unique")
        if any(c.replace("_", "").casefold() in forbidden for c in channels):
            raise ValueError("labels and identifiers are forbidden channels")
        values = tuple(tuple(None if v is None else _number(v) for v in row) for row in self.values)
        if len(values) != len(times) or any(len(row) != len(channels) for row in values):
            raise ValueError("sensor matrix dimensions do not match times/channels")
        object.__setattr__(self, "times", times)
        object.__setattr__(self, "channels", channels)
        object.__setattr__(self, "values", values)


@dataclass(frozen=True)
class Frame:
    time: float
    values: tuple[float | None, ...]
    revealed: tuple[bool, ...]


@dataclass(frozen=True)
class Observation:
    """Only this object crosses into a policy; no raw episode or truth reference."""
    channels: tuple[str, ...]
    history: tuple[Frame, ...]
    costs: tuple[tuple[str, float], ...]
    available: tuple[str, ...]
    remaining_budget: float


@dataclass(frozen=True)
class AuditEvent:
    kind: str
    time: float
    channel: str | None
    value: float | None
    charged_cost: float
    remaining_budget: float


class Replay:
    """Trusted engine. Query once per channel/sample; never backfill old history."""

    def __init__(self, episode, initial, costs, budget):
        self._episode = episode
        self._initial = tuple(initial)
        if len(set(self._initial)) != len(self._initial) or not set(self._initial) <= set(episode.channels):
            raise ValueError("initial channels must be unique episode channels")
        if set(costs) != set(episode.channels) - set(self._initial):
            raise ValueError("costs must describe exactly the additional channels")
        self._costs = {c: Decimal(str(_number(costs[c]))) for c in episode.channels if c in costs}
        self._budget = Decimal(str(_number(budget)))
        if self._budget < 0 or any(c <= 0 for c in self._costs.values()):
            raise ValueError("budget must be nonnegative and query costs positive")
        self.reset()

    def _new_frame(self):
        e = self._episode
        mask = tuple(c in self._initial for c in e.channels)
        return Frame(e.times[self._index], tuple(v if m else None for v, m in zip(e.values[self._index], mask)), mask)

    def _log(self, kind, channel=None, value=None, charged=0):
        self._audit.append(AuditEvent(kind, self._frames[-1].time, channel, value, float(charged), float(self._remaining)))

    @property
    def audit(self):
        return tuple(self._audit)

    def reset(self):
        self._index, self._remaining = 0, self._budget
        self._frames = [self._new_frame()]
        self._audit = []
        self._log("reset")

    def snapshot(self):
        revealed = self._frames[-1].revealed
        available = tuple(c for i, c in enumerate(self._episode.channels)
                          if not revealed[i] and self._costs[c] <= self._remaining)
        return Observation(self._episode.channels, tuple(self._frames), tuple((c, float(v)) for c, v in self._costs.items()),
                           available, float(self._remaining))

    def acquire(self, channel):
        if channel not in self._episode.channels:
            raise ValueError("unknown channel")
        i = self._episode.channels.index(channel)
        frame = self._frames[-1]
        if frame.revealed[i]:
            self._log("cached", channel, frame.values[i])
            return frame.values[i]
        cost = self._costs[channel]
        if cost > self._remaining:
            raise ValueError("insufficient episode budget")
        value = self._episode.values[self._index][i]
        values, mask = list(frame.values), list(frame.revealed)
        values[i], mask[i] = value, True
        self._remaining -= cost
        self._frames[-1] = Frame(frame.time, tuple(values), tuple(mask))
        self._log("acquire", channel, value, cost)
        return value

    def advance(self):
        if self._index + 1 >= len(self._episode.times):
            raise StopIteration("end of episode")
        self._index += 1
        self._frames.append(self._new_frame())
        self._log("advance")
