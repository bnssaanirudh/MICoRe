"""Offline sequential revision accounting. Ground truth never enters policy observations.

Episode identifiers group a trace; they do not establish statistical independence.
This module reports descriptive fractions only, without a risk certificate.
"""
from dataclasses import dataclass


def _label(value, *, optional=False):
    if value is None and optional:
        return
    if type(value) not in (int, str) or (isinstance(value, str) and not value.strip()):
        raise ValueError('labels must be nonempty strings or integers; null only for no commitment')


@dataclass(frozen=True)
class Decision:
    episode: str
    step: int
    previous: int | str | None
    candidate: int | str | None
    action: str

    def __post_init__(self):
        if not isinstance(self.episode, str) or not self.episode.strip():
            raise ValueError('episode must be a nonempty string')
        if type(self.step) is not int or self.step < 0:
            raise ValueError('step must be a nonnegative integer')
        _label(self.previous, optional=True)
        _label(self.candidate, optional=True)
        if self.action not in ('initial', 'retain', 'revise', 'defer'):
            raise ValueError('unknown action')
        if self.action == 'initial' and (self.previous is not None or self.candidate is None):
            raise ValueError('initial requires no previous commitment and a candidate')
        if self.action == 'retain' and self.previous is None:
            raise ValueError('retain requires a previous commitment')
        if self.action == 'revise' and (self.previous is None or self.candidate is None
                                        or self.previous == self.candidate):
            raise ValueError('revise requires distinct previous and candidate labels')

    @property
    def committed(self):
        if self.action in ('initial', 'revise'):
            return self.candidate
        return self.previous if self.action == 'retain' else None


def _fraction(numerator, denominator):
    return {'numerator': numerator, 'denominator': denominator,
            'value': numerator / denominator if denominator else None}


def evaluate(decisions, truth):
    """Score a chronological trace against exact, separately supplied (episode, step) labels.

    Each episode begins without a commitment. Deferral clears the commitment;
    a later initial commitment is counted separately from an accepted revision.
    Labels may change with fault onset: correctness uses the current step's label.
    Fractions over decisions are not confidence intervals over independent runs.
    """
    decisions = tuple(decisions)
    if any(not isinstance(d, Decision) for d in decisions):
        raise ValueError('trace entries must be Decision records')
    keys = [(d.episode, d.step) for d in decisions]
    if len(set(keys)) != len(keys) or set(keys) != set(truth):
        raise ValueError('duplicate trace keys or truth does not match the trace exactly')
    for value in truth.values():
        _label(value)
    fields = ('decisions', 'initial_commits', 'revision_opportunities', 'accepted_revisions',
              'beneficial_revisions', 'harmful_revisions', 'neutral_revisions', 'retentions',
              'missed_corrections_by_retention', 'correct_preservations', 'deferrals',
              'deferred_correct_candidates', 'initially_correct_opportunities',
              'initially_incorrect_opportunities', 'beneficial_opportunities',
              'committed_steps', 'correct_committed_steps')
    counts = dict.fromkeys(fields, 0)
    episodes = {}
    for d in decisions:
        state = episodes.setdefault(d.episode, {'episode': d.episode, 'last_step': -1,
                                               'final_label': None, 'harmful_revisions': 0,
                                               'final_correct': False})
        if d.step <= state['last_step'] or d.previous != state['final_label']:
            raise ValueError('nonchronological steps or broken commitment continuity')
        y = truth[d.episode, d.step]
        previous_correct = d.previous is not None and d.previous == y
        candidate_correct = d.candidate is not None and d.candidate == y
        opportunity = d.previous is not None and d.candidate is not None and d.previous != d.candidate
        counts['decisions'] += 1
        if opportunity:
            counts['revision_opportunities'] += 1
            counts['initially_correct_opportunities' if previous_correct
                   else 'initially_incorrect_opportunities'] += 1
            counts['beneficial_opportunities'] += int(candidate_correct)
        if d.action == 'initial':
            counts['initial_commits'] += 1
        elif d.action == 'revise':
            counts['accepted_revisions'] += 1
            kind = 'beneficial' if candidate_correct else 'harmful' if previous_correct else 'neutral'
            counts[kind + '_revisions'] += 1
            state['harmful_revisions'] += int(kind == 'harmful')
        elif d.action == 'retain':
            counts['retentions'] += 1
            counts['missed_corrections_by_retention'] += int(opportunity and candidate_correct)
            counts['correct_preservations'] += int(opportunity and previous_correct)
        else:
            counts['deferrals'] += 1
            counts['deferred_correct_candidates'] += int(candidate_correct)
        committed = d.committed
        correct = committed is not None and committed == y
        counts['committed_steps'] += int(committed is not None)
        counts['correct_committed_steps'] += int(correct)
        state.update(last_step=d.step, final_label=committed, final_correct=bool(correct))
    counts.update(episodes=len(episodes),
                  harmful_episodes=sum(s['harmful_revisions'] > 0 for s in episodes.values()),
                  final_committed_episodes=sum(s['final_label'] is not None for s in episodes.values()),
                  final_correct_episodes=sum(s['final_correct'] for s in episodes.values()))
    ratios = {
        'harm_per_accepted_revision': ('harmful_revisions', 'accepted_revisions'),
        'benefit_per_accepted_revision': ('beneficial_revisions', 'accepted_revisions'),
        'harm_per_initially_correct_opportunity': ('harmful_revisions', 'initially_correct_opportunities'),
        'benefit_per_initially_incorrect_opportunity': ('beneficial_revisions', 'initially_incorrect_opportunities'),
        'beneficial_opportunity_capture': ('beneficial_revisions', 'beneficial_opportunities'),
        'revision_coverage': ('accepted_revisions', 'revision_opportunities'),
        'commitment_coverage': ('committed_steps', 'decisions'),
        'accuracy_when_committed': ('correct_committed_steps', 'committed_steps'),
        'harmful_episode_fraction': ('harmful_episodes', 'episodes'),
        'final_correct_fraction': ('final_correct_episodes', 'episodes'),
        'final_commitment_coverage': ('final_committed_episodes', 'episodes'),
        'final_accuracy_when_committed': ('final_correct_episodes', 'final_committed_episodes'),
    }
    return {'schema_version': 1, 'kind': 'descriptive_offline_revision_evaluation',
            'independence_verified': False, 'risk_certificate': None, 'counts': counts,
            'rates': {name: _fraction(counts[n], counts[d]) for name, (n, d) in ratios.items()},
            'episodes': list(episodes.values())}
