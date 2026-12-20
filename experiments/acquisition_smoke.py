"""Engineering-only V8 replay check on a locked Chambers development recording.

No classifier is fitted, no held-out signals are loaded, and no accuracy/risk claim is made.
Run after committing this script and the engineering protocol; results are never overwritten.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from micore_fuse.acquisition import Replay, FixedOrder, SeededRandom, play
from micore_fuse.acquisition.datasets import chambers_development
from micore_fuse.data.chambers import S, G
from micore_fuse.data.manifest import sha256_file
from micore_fuse.provenance import provenance

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs/acquisition_protocol_v1.md"


def trace_hash(trace):
    return hashlib.sha256(json.dumps([asdict(e) for e in trace], sort_keys=True, allow_nan=False).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", default="blue_mid")
    parser.add_argument("--output", type=Path, default=ROOT / "results/acquisition/engineering_smoke.json")
    args = parser.parse_args()
    dev = json.loads((ROOT / "results/protocol/splits.json").read_text())["chambers"]["development"]
    if args.recording not in dev:
        parser.error("only locked development recordings are allowed")
    dest = args.output.resolve()
    if ROOT / "results/acquisition" not in dest.parents or dest.suffix != ".json":
        parser.error("output must be a JSON file under results/acquisition")
    if dest.exists():
        raise FileExistsError(f"refusing to overwrite {dest}")
    prov = provenance("chambers_lt_interventions_standard_v1")
    if prov["git_dirty"]:
        raise RuntimeError("commit tracked changes before running the engineering smoke")
    config = {"recording": args.recording, "rows": 64, "initial": S, "additional": G,
              "budget": 12, "costs": {c: 1 for c in G}, "seed": 20261212,
              "cost_unit": "proxy unit per additional channel-sample"}
    episode = chambers_development(args.recording, limit=config["rows"])
    summaries = {}
    for name, policy in (("fixed_order", FixedOrder(G)), ("seeded_random", SeededRandom(config["seed"]))):
        replay = Replay(episode, initial=S, costs=config["costs"], budget=config["budget"])
        first = play(replay, policy)
        repeated = play(replay, policy)
        assert first == repeated, "same-seed replay changed"
        summaries[name] = {
            "steps": 1 + sum(e.kind == "advance" for e in first),
            "charged_queries": sum(e.kind == "acquire" for e in first),
            "cached_queries": sum(e.kind == "cached" for e in first),
            "missing_acquired_readings": sum(e.kind == "acquire" and e.value is None for e in first),
            "spent_budget": sum(e.charged_cost for e in first),
            "remaining_budget": replay.snapshot().remaining_budget,
            "same_seed_repeat_identical": first == repeated,
            "audit_trace_sha256": trace_hash(first),
        }
    code = ["experiments/acquisition_smoke.py"] + [str(p.relative_to(ROOT)).replace("\\", "/")
                                                    for p in sorted((ROOT / "src/micore_fuse/acquisition").glob("*.py"))]
    out = {"purpose": "engineering smoke only; no performance comparison", "no_models_fitted": True,
           "provenance": prov, "extension_protocol_sha256": sha256_file(PROTOCOL),
           "config": config, "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
           "code_sha256": {p: sha256_file(ROOT / p) for p in code}, "policies": summaries,
           "raw_observations_exported": False}
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(out, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"output": str(dest), "policies": summaries}, indent=2))


if __name__ == "__main__":
    main()
