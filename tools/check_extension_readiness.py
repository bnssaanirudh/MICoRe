"""Metadata/hash preflight and calibration sample planning. Never authorises training."""
import argparse
import json
from pathlib import Path

from micore_fuse.acquisition.calibration_feasibility import zero_harm_feasibility
from micore_fuse.acquisition.tep_readiness import audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    report = audit(args.root)
    groups = len(report['candidate_groups']['calibration']['runs'])
    report['calibration_planning'] = {
        'unit': 'numeric run group, with all fault classes kept together; independence still unverified',
        'procedure': 'packet Bonferroni zero-event illustration, not the old fixed-sequence TEP study',
        'examples': [zero_harm_feasibility(groups=groups, target=0.05, confidence=0.95, policies=k)
                     for k in (1, 10)],
    }
    report['training_authorised'] = False
    print(json.dumps(report, indent=2, allow_nan=False))
    return 2  # Candidate data and no frozen research protocol, including when files match.


if __name__ == '__main__':
    raise SystemExit(main())
