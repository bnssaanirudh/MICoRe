"""Best-case binomial calibration arithmetic; does not certify a policy or independence."""
import math
from numbers import Real


def zero_harm_feasibility(*, groups, target, confidence, policies):
    """Exact zero-event upper bound using delta/K, for planning under stated assumptions.

    Groups must be genuinely independent representative Bernoulli episodes for this
    calculation to apply. Repeated windows, correlated fault classes or a different
    calibration procedure cannot be substituted. Observed errors require more data.
    """
    if type(groups) is not int or groups < 0 or type(policies) is not int or policies < 1:
        raise ValueError('nonnegative integer groups and positive integer policies required')
    for value in (target, confidence):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not 0 < value < 1:
            raise ValueError('target and confidence must be finite and strictly between zero and one')
    log_delta = math.log1p(-confidence) - math.log(policies)
    minimum = math.ceil(log_delta / math.log1p(-target))
    bound = -math.expm1(log_delta / groups) if groups else 1.0
    return {'independent_groups_assumed': groups, 'target': float(target),
            'confidence': float(confidence), 'policies': policies,
            'minimum_zero_harm_groups': minimum, 'best_case_upper_bound': bound,
            'zero_harm_target_feasible': groups >= minimum,
            'certificate_issued': False}
