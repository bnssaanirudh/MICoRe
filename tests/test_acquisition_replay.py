"""Behavioral leakage and budget checks for the new, separate acquisition workstream."""
from dataclasses import FrozenInstanceError, asdict
import json
from pathlib import Path

import pytest

from micore_fuse.acquisition import Episode, Replay, FixedOrder, SeededRandom, play
from micore_fuse.acquisition.datasets import chambers_development


def episode():
    return Episode(times=(0, 1, 2), channels=("base", "x", "z"),
                   values=((1, 101, 201), (2, 102, None), (3, 103, 203)))


def replay(budget=2):
    return Replay(episode(), initial=("base",), costs={"x": 1, "z": 1}, budget=budget)


def test_snapshot_has_only_revealed_values_and_no_future_times():
    r = replay()
    o = r.snapshot()
    assert len(o.history) == 1
    assert o.history[0].time == 0
    assert o.history[0].values == (1, None, None)
    assert o.history[0].revealed == (True, False, False)
    assert not ({"labels", "target", "episode", "episode_id", "onset", "future"} & asdict(o).keys())
    with pytest.raises(FrozenInstanceError):
        o.remaining_budget = 100


def test_acquisition_is_current_only_and_old_snapshot_is_immutable():
    r = replay()
    before = r.snapshot()
    assert r.acquire("x") == 101
    r.advance()
    after = r.snapshot()
    assert after.history[0].values == (1, 101, None)
    assert after.history[1].values == (2, None, None)
    assert before.history[0].values == (1, None, None)
    assert after.available == ("x", "z")
    assert r.acquire("x") == 102
    assert r.snapshot().remaining_budget == 0


def test_duplicate_query_is_cached_and_missing_query_is_charged():
    r = replay()
    assert r.acquire("x") == r.acquire("x") == 101
    assert r.snapshot().remaining_budget == 1
    assert r.audit[-1].charged_cost == 0
    r.advance()
    assert r.acquire("z") is None
    frame = r.snapshot().history[-1]
    assert frame.values[-1] is None and frame.revealed[-1] is True
    assert r.snapshot().remaining_budget == 0


def test_failed_actions_are_atomic_and_endpoint_does_not_advance():
    r = replay(budget=0)
    before = (r.snapshot(), r.audit)
    with pytest.raises(ValueError, match="budget"):
        r.acquire("x")
    with pytest.raises(ValueError, match="channel"):
        r.acquire("future")
    assert (r.snapshot(), r.audit) == before
    r.advance()
    r.advance()
    before = (r.snapshot(), r.audit)
    with pytest.raises(StopIteration):
        r.advance()
    assert (r.snapshot(), r.audit) == before


def test_decimal_budget_does_not_overspend_or_reject_exact_total():
    r = Replay(episode(), initial=("base",), costs={"x": 0.1, "z": 0.2}, budget=0.3)
    r.acquire("x")
    r.acquire("z")
    assert r.snapshot().remaining_budget == 0
    r.advance()
    with pytest.raises(ValueError, match="budget"):
        r.acquire("x")


def test_reset_and_policy_seed_reproduce_entire_trace():
    r, p = replay(budget=4), SeededRandom(23)
    a = play(r, p)
    assert a == play(r, p)
    assert sum(e.charged_cost for e in a) == 4
    assert r.snapshot().history[-1].time == 2
    r.reset()
    assert len(r.snapshot().history) == 1 and r.snapshot().remaining_budget == 4


def test_fixed_order_skips_unaffordable_channel_and_runner_rejects_bad_policy():
    r = Replay(episode(), initial=("base",), costs={"x": 2, "z": 1}, budget=1)
    trace = play(r, FixedOrder(("x", "z")))
    assert [e.channel for e in trace if e.kind == "acquire"] == ["z"]

    class BadPolicy:
        def reset(self):
            pass

        def choose(self, observation):
            return "base"  # already visible; prevents endless cached queries

    with pytest.raises(ValueError, match="feasible"):
        play(replay(), BadPolicy())


@pytest.mark.parametrize("changes", [
    {"times": (0, 0, 2)}, {"times": (0, float("nan"), 2)},
    {"channels": ("base", "base", "z")}, {"values": ((1, 2),)},
    {"channels": ("base", "faultNumber", "z")},
    {"values": ((1, float("inf"), 3), (2, 4, 5), (3, 5, 6))},
])
def test_malformed_or_label_bearing_episodes_rejected(changes):
    args = dict(times=(0, 1, 2), channels=("base", "x", "z"), values=((1, 2, 3),) * 3)
    args.update(changes)
    with pytest.raises(ValueError):
        Episode(**args)


@pytest.mark.parametrize("costs,budget,initial", [
    ({"x": 0, "z": 1}, 1, ("base",)), ({"x": -1, "z": 1}, 1, ("base",)),
    ({"x": 1, "z": 1}, -1, ("base",)), ({"x": 1, "z": 1}, float("inf"), ("base",)),
    ({"x": 1}, 1, ("base",)), ({"x": 1, "z": 1}, 1, ("absent",)),
])
def test_invalid_cost_contract_is_rejected(costs, budget, initial):
    with pytest.raises(ValueError):
        Replay(episode(), initial=initial, costs=costs, budget=budget)


def test_episode_copies_caller_owned_data():
    values = [[1, 2]]
    e = Episode(times=[0], channels=["base", "extra"], values=values)
    values[0][0] = 99
    assert e.values == ((1, 2),)


def test_heldout_adapter_rejects_before_signal_read(tmp_path, monkeypatch):
    p = tmp_path / "results/protocol"
    p.mkdir(parents=True)
    (p / "splits.json").write_text(json.dumps({"chambers": {"development": ["blue_mid"], "test": ["blue_strong"]}}))
    def forbidden_read(*args, **kwargs):
        raise AssertionError("signal values were read")
    monkeypatch.setattr("pandas.read_csv", forbidden_read)
    with pytest.raises(ValueError, match="development"):
        chambers_development("blue_strong", root=tmp_path)


def test_policy_never_receives_future_or_hidden_values():
    r = replay(budget=1)

    class Inspector:
        def reset(self):
            self.observations = []

        def choose(self, observation):
            self.observations.append(observation)
            assert max(f.time for f in observation.history) == observation.history[-1].time
            for f in observation.history:
                assert all(v is None for v, mask in zip(f.values, f.revealed) if not mask)
            return None

    p = Inspector()
    play(r, p)
    assert [o.history[-1].time for o in p.observations] == [0, 1, 2]
    assert all(o.history[-1].values[1:] == (None, None) for o in p.observations)


def test_unrevealed_and_future_values_cannot_change_policy_observation():
    a = replay()
    changed = Episode(times=(0, 1, 999), channels=("base", "x", "z"),
                      values=((1, -888, None), (2, 999, 777), (555, -9, -10)))
    b = Replay(changed, initial=("base",), costs={"x": 1, "z": 1}, budget=2)
    assert a.snapshot() == b.snapshot()
    a.advance()
    b.advance()
    assert a.snapshot() == b.snapshot()
