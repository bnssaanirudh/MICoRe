"""Score saved decisions offline, with labels in a separate input file. No fitting or certification."""
import argparse
import hashlib
import json
from pathlib import Path

from micore_fuse.acquisition.evaluation import Decision, evaluate
from micore_fuse.acquisition import evaluation as accounting


def score_files(trace_path, truth_path):
    trace_path, truth_path = Path(trace_path), Path(truth_path)
    trace_bytes, truth_bytes = trace_path.read_bytes(), truth_path.read_bytes()
    decisions = [Decision(**row) for row in json.loads(trace_bytes)]
    rows = json.loads(truth_bytes)
    truth = {}
    for row in rows:
        if set(row) != {'episode', 'step', 'label'}:
            raise ValueError('truth rows require only episode, step, label')
        key = (row['episode'], row['step'])
        if type(key[0]) is not str or type(key[1]) is not int or key in truth:
            raise ValueError('invalid or duplicate truth key')
        truth[key] = row['label']
    result = evaluate(decisions, truth)
    result['inputs_sha256'] = {
        'trace': hashlib.sha256(trace_bytes).hexdigest(),
        'truth': hashlib.sha256(truth_bytes).hexdigest(),
        'evaluator': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'accounting': hashlib.sha256(Path(accounting.__file__).read_bytes()).hexdigest(),
    }
    result['notice'] = 'Offline accounting only. No model fit, independent-run inference or risk certificate.'
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace', required=True, type=Path)
    parser.add_argument('--truth', required=True, type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.output and args.output.resolve() in {args.trace.resolve(), args.truth.resolve()}:
        parser.error('output must not overwrite either input')
    try:
        result = score_files(args.trace, args.truth)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    payload = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding='utf-8')
    else:
        print(payload, end='')


if __name__ == '__main__':
    main()
