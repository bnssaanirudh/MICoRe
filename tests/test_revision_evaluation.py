import pytest

from micore_fuse.acquisition.evaluation import Decision, evaluate


def test_revision_counts_keep_neutral_changes_and_denominators_separate():
    decisions = [
        Decision('a', 0, None, 'wrong', 'initial'),
        Decision('a', 1, 'wrong', 'right', 'revise'),
        Decision('a', 2, 'right', 'wrong', 'retain'),
        Decision('a', 3, 'right', 'wrong', 'revise'),
        Decision('a', 4, 'wrong', 'other', 'revise'),
        Decision('a', 5, 'other', 'right', 'retain'),
        Decision('b', 0, None, 'right', 'defer'),
    ]
    truth = {(d.episode, d.step): 'right' for d in decisions}
    report = evaluate(decisions, truth)
    counts = report['counts']
    assert counts['beneficial_revisions'] == counts['harmful_revisions'] == counts['neutral_revisions'] == 1
    assert counts['accepted_revisions'] == 3
    assert counts['missed_corrections_by_retention'] == 1
    assert counts['correct_preservations'] == 1
    assert counts['deferred_correct_candidates'] == 1
    assert report['rates']['harm_per_accepted_revision'] == {'numerator': 1, 'denominator': 3, 'value': 1 / 3}
    assert report['rates']['harm_per_initially_correct_opportunity']['denominator'] == 2
    assert report['rates']['harmful_episode_fraction']['value'] == 0.5
    assert report['rates']['final_correct_fraction']['value'] == 0
    assert report['rates']['final_commitment_coverage']['value'] == 0.5


def test_empty_denominators_are_undefined_and_deferral_is_not_correct():
    d = Decision('a', 0, None, 2, 'defer')
    report = evaluate([d], {('a', 0): 2})
    assert report['rates']['harm_per_accepted_revision']['value'] is None
    assert report['rates']['final_accuracy_when_committed']['value'] is None
    assert report['rates']['final_correct_fraction']['value'] == 0
    assert report['counts']['initial_commits'] == 0
    assert evaluate([], {})['rates']['harmful_episode_fraction']['value'] is None


def test_deferral_clears_commitment_and_reinitialisation_is_not_a_revision():
    ds = [Decision('a', 1, None, 1, 'initial'), Decision('a', 2, 1, 2, 'defer'),
          Decision('a', 3, None, 2, 'initial')]
    report = evaluate(ds, {('a', i): 2 for i in (1, 2, 3)})
    assert report['counts']['initial_commits'] == 2
    assert report['counts']['accepted_revisions'] == 0
    assert report['rates']['final_correct_fraction']['value'] == 1


def test_interleaved_episodes_have_separate_state_and_any_harm_is_per_episode():
    ds = [Decision('a', 0, None, 1, 'initial'), Decision('b', 0, None, 2, 'initial'),
          Decision('a', 1, 1, 2, 'revise'), Decision('a', 2, 2, 1, 'revise'),
          Decision('a', 3, 1, 2, 'revise')]
    report = evaluate(ds, {(d.episode, d.step): 1 for d in ds})
    assert report['counts']['harmful_revisions'] == 2
    assert report['counts']['harmful_episodes'] == 1
    assert report['episodes'][0]['harmful_revisions'] == 2
    assert report['independence_verified'] is False


@pytest.mark.parametrize('args', [
    ('', 0, None, 1, 'initial'), ('a', True, None, 1, 'initial'),
    ('a', -1, None, 1, 'initial'), ('a', 0, None, 1, 'retain'),
    ('a', 0, 1, 1, 'revise'), ('a', 0, None, 1, 'revise'),
    ('a', 0, 1, 2, 'initial'), ('a', 0, None, None, 'initial'),
    ('a', 0, None, True, 'initial'), ('a', 0, None, 1.0, 'initial'),
    ('a', 0, None, 1, 'accept'),
])
def test_invalid_decisions_fail(args):
    with pytest.raises(ValueError):
        Decision(*args)


@pytest.mark.parametrize('ds', [
    [Decision('a', 0, None, 1, 'initial'), Decision('a', 0, 1, 2, 'revise')],
    [Decision('a', 2, None, 1, 'initial'), Decision('a', 1, 1, 2, 'revise')],
    [Decision('a', 0, None, 1, 'initial'), Decision('a', 1, 2, 1, 'revise')],
    [Decision('a', 0, 1, 2, 'revise')],
])
def test_duplicate_out_of_order_or_broken_state_rejected(ds):
    with pytest.raises(ValueError):
        evaluate(ds, {(d.episode, d.step): 1 for d in ds})


@pytest.mark.parametrize('truth', [{}, {('a', 0): 1, ('b', 0): 2}, {('a', 0): None}])
def test_truth_must_match_trace_exactly(truth):
    with pytest.raises(ValueError):
        evaluate([Decision('a', 0, None, 1, 'initial')], truth)
