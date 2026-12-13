import pytest

from micore_fuse.acquisition.calibration_feasibility import zero_harm_feasibility


def test_packet_zero_harm_sample_requirements_and_candidate_shortfall():
    one = zero_harm_feasibility(groups=50, target=0.05, confidence=0.95, policies=1)
    ten = zero_harm_feasibility(groups=50, target=0.05, confidence=0.95, policies=10)
    assert one['minimum_zero_harm_groups'] == 59
    assert ten['minimum_zero_harm_groups'] == 104
    assert not one['zero_harm_target_feasible'] and not ten['zero_harm_target_feasible']
    assert one['best_case_upper_bound'] > 0.05
    assert ten['best_case_upper_bound'] > one['best_case_upper_bound']


def test_boundary_no_groups_and_no_certificate_claim():
    result = zero_harm_feasibility(groups=104, target=0.05, confidence=0.95, policies=10)
    assert result['zero_harm_target_feasible']
    assert result['best_case_upper_bound'] <= 0.05
    assert not zero_harm_feasibility(groups=103, target=0.05, confidence=0.95, policies=10)['zero_harm_target_feasible']
    assert zero_harm_feasibility(groups=0, target=0.05, confidence=0.95, policies=1)['best_case_upper_bound'] == 1
    assert result['certificate_issued'] is False


@pytest.mark.parametrize('kwargs', [
    {'groups': -1}, {'groups': True}, {'groups': 2.5}, {'policies': 0}, {'policies': True},
    {'target': 0}, {'target': 1}, {'target': float('nan')}, {'confidence': 0},
    {'confidence': 1}, {'confidence': float('inf')}, {'target': True},
])
def test_invalid_assumptions_rejected(kwargs):
    args = dict(groups=50, target=0.05, confidence=0.95, policies=1)
    args.update(kwargs)
    with pytest.raises(ValueError):
        zero_harm_feasibility(**args)
