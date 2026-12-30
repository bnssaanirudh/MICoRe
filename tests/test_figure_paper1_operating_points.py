import pandas as pd
import pytest

from experiments.figure_paper1_operating_points import points


def test_beta_two_only_and_no_deduplication():
    row = dict(beta=2, override_rate=.2, utility=-.01, harm=.5, evaluation_units=20)
    df = pd.DataFrame([row, row, dict(row, beta=5)])
    p = points(df, 20)
    assert len(p) == 2
    assert p.utility.iloc[0] == -1
    assert p.override_rate.iloc[0] == 20
    assert p.harm.iloc[0] == 50


@pytest.mark.parametrize('change', [dict(harm=1.1), dict(override_rate=-1),
                                    dict(utility=float('nan')), dict(evaluation_units=19)])
def test_invalid_operating_point_rejected(change):
    row = dict(beta=2, override_rate=.2, utility=-.01, harm=.5, evaluation_units=20)
    with pytest.raises(ValueError):
        points(pd.DataFrame([dict(row, **change)]), 20)

