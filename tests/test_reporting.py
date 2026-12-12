"""Reporting must preserve estimands, adverse results and source counts."""
import copy
import json
from pathlib import Path

import pytest

from micore_fuse.reporting import build_tables, write_assets

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def sources():
    return {name: json.loads((ROOT / path).read_text()) for name, path in {
        "primary": "results/phase6/test_chambers_heldout.json",
        "harm": "results/phase6/harm_chambers.json",
        "tep": "results/tep/test.json",
        "learning": "results/phase6/learning_curve_chambers.json",
        "shift": "results/phase6/h5_liuice.json",
    }.items()}


def test_primary_and_holm_are_taken_from_heldout_estimand(sources):
    rows = build_tables(sources)["chambers_contrasts"]
    primary = next(r for r in rows if r["primary"])
    assert primary["contrast"] == "G3-G1+"
    assert primary["mean"] == pytest.approx(0.00135)
    assert primary["ci_low"] < 0 < primary["ci_high"]
    assert next(r for r in rows if r["contrast"] == "G3-G3piD")["p_holm"] == 0.0368
    assert next(r for r in rows if r["contrast"] == "G3-B3")["p_holm"] is None


def test_tep_uses_own_denominator_and_keeps_target_exceedance(sources):
    s = copy.deepcopy(sources)
    for gate in s["tep"]["ltt"]["gates"].values():
        gate["alpha=0.02/harm"]["test_runs"] = 1900
    rows = build_tables(s)["tep_run_harm"]
    row = next(r for r in rows if r["gate"] == "G2" and r["alpha"] == 0.02)
    assert row["observed_harm"] == 38 / 1900
    assert row["development_quantile_position"] == 0.15
    assert "test_acceptance_rate" not in row
    actual = next(r for r in build_tables(sources)["tep_run_harm"] if r["gate"] == "G2" and r["alpha"] == 0.02)
    assert actual["observed_harm"] > actual["alpha"]


def test_harm_rates_have_distinct_denominators(sources):
    row = next(r for r in build_tables(sources)["chambers_harm"] if r["gate"] == "G3")
    assert row["any_flip_share"] == 4 / 20
    assert row["mean_window_flip_rate"] == 0.0119


def test_learning_preserves_h2_and_pair_support_axis(sources):
    tables = build_tables(sources)
    rows = [r for r in tables["chambers_learning"] if r["contrast"] == "G3-G1+"]
    assert [r["retained_related_pairs"] for r in rows] == ["0", "1", "2", "all"]
    assert tables["chambers_H2"][0]["mean"] == pytest.approx(0.00595)
    assert tables["chambers_H2"][0]["supported"] is False


def test_relative_shift_pass_does_not_hide_negative_absolute_utility(sources):
    row = next(r for r in build_tables(sources)["liuice_shift"] if r["study"] == "cycle")
    assert row["gap_tolerance_pass"] is True
    assert row["G3_utility"] < 0 and row["comparator_utility"] < 0
    assert row["recordings"] == 19


def test_dirty_inputs_and_impossible_counts_are_rejected(sources):
    bad = copy.deepcopy(sources)
    bad["primary"]["provenance"]["git_dirty"] = True
    with pytest.raises(ValueError, match="dirty"):
        build_tables(bad)
    bad = copy.deepcopy(sources)
    bad["tep"]["ltt"]["gates"]["G2"]["alpha=0.02/harm"]["test_runs_with_harm"] = 1801
    with pytest.raises(ValueError, match="counts"):
        build_tables(bad)


def test_export_is_deterministic_and_does_not_modify_sources(tmp_path):
    before = {p: p.read_bytes() for p in (ROOT / "results").rglob("*.json")}
    write_assets(ROOT, tmp_path, figures=False)
    first = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    write_assets(ROOT, tmp_path, figures=False)
    assert first == {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert all(p.read_bytes() == b for p, b in before.items())
    manifest = json.loads((tmp_path / "sources.json").read_text())
    assert set(manifest["inputs"]) == {
        "results/phase6/test_chambers_heldout.json",
        "results/phase6/harm_chambers.json", "results/tep/test.json",
        "results/phase6/learning_curve_chambers.json", "results/phase6/h5_liuice.json",
    }
    assert all(len(v["sha256"]) == 64 for v in manifest["inputs"].values())
