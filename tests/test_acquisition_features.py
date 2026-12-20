import numpy as np
import pytest

from micore_fuse.acquisition import Episode, Replay
from micore_fuse.acquisition.features import feature_names, masked_features


def replay(hidden=1000):
    episode = Episode((0, 2, 5), ('s', 'g'), ((0, hidden), (2, hidden + 1), (5, hidden + 2)))
    return Replay(episode, initial=('s',), costs={'g': 1}, budget=3)


def test_hidden_values_never_enter_features_and_zero_is_observed():
    a, b = replay(100), replay(-999)
    np.testing.assert_array_equal(masked_features(a.snapshot()), masked_features(b.snapshot()))
    names = feature_names(('s', 'g'))
    v = dict(zip(names, masked_features(a.snapshot()), strict=True))
    assert v['s.current_value'] == 0 and v['s.current_revealed'] == 1
    assert v['g.current_value'] == 0 and v['g.current_revealed'] == 0
    assert v['g.any_available'] == 0


def test_stale_reading_age_and_statistics_use_revealed_history_only():
    r = replay(7)
    r.acquire('g')
    r.advance()
    r.advance()
    v = dict(zip(feature_names(('s', 'g')), masked_features(r.snapshot()), strict=True))
    assert v['g.current_revealed'] == 0 and v['g.last_value'] == 7
    assert v['g.age'] == 5 and v['g.revealed_fraction'] == 1 / 3
    assert v['g.mean'] == 7 and v['g.std'] == v['g.slope'] == 0
    assert v['s.slope'] == pytest.approx(1)
    assert np.isfinite(list(v.values())).all()


def test_history_window_excludes_old_readings_without_backfilling():
    r = replay(7)
    r.acquire('g')
    r.advance()
    r.advance()
    v = dict(zip(feature_names(('s', 'g')), masked_features(r.snapshot(), window=2), strict=True))
    assert v['g.any_available'] == 0 and v['g.last_value'] == 0
    assert v['s.mean'] == 3.5 and v['s.slope'] == 1


@pytest.mark.parametrize('window', [0, -1, True, 1.5])
def test_invalid_window_rejected(window):
    with pytest.raises(ValueError):
        masked_features(replay().snapshot(), window=window)


def test_deterministic_schema_and_no_future_change():
    r = replay()
    before = masked_features(r.snapshot())
    r.advance()
    assert len(before) == len(feature_names(('s', 'g'))) == 22
    np.testing.assert_array_equal(before, masked_features(replay().snapshot()))


def test_paid_missing_reading_is_distinct_from_hidden_and_observed_zero():
    r = Replay(Episode((0,), ('s', 'g'), ((0, None),)), initial=('s',), costs={'g': 1}, budget=1)
    hidden = masked_features(r.snapshot())
    r.acquire('g')
    v = dict(zip(feature_names(('s', 'g')), masked_features(r.snapshot()), strict=True))
    assert v['g.current_revealed'] == 1 and v['g.current_available'] == 0
    assert v['g.revealed_fraction'] == 1 and v['g.available_fraction'] == 0
    assert not np.array_equal(hidden, masked_features(r.snapshot()))
