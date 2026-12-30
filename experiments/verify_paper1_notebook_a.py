"""Verify the original externally executed Notebook A evidence ZIP; no model refit."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile

def verify(path):
    archive_sha = hashlib.file_digest(path.open("rb"), "sha256").hexdigest()
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        def read_json(name):
            return json.loads(z.read(name))
        manifest = read_json("evidence_sha256.json")
        for name, expected in manifest.items():
            assert hashlib.sha256(z.read(name)).hexdigest() == expected, name
        complete = read_json("completion.json")
        provenance = read_json("provenance.json")
        assert provenance["mode"] == complete["source_mode"] == "retrospective"
        partitions = read_json("split_plan.json")
        assert partitions == provenance["splits"]
        for p in partitions:
            assert set(p) == {"fit", "gate", "threshold", "test"}
            combined = sum(p.values(), [])
            assert len(combined) == len(set(combined)) == 50
        assert sorted(sum([p["test"] for p in partitions], [])) == list(range(1, 51))
        receipts = [n for n in z.namelist() if n.endswith("/done.json")]
        assert len(receipts) == complete["completed_shards"] == 20
        for receipt in receipts:
            for name, expected in read_json(receipt).items():
                assert hashlib.sha256(z.read(receipt.rsplit("/", 1)[0]+"/"+name)).hexdigest() == expected
        audit = read_json("prefix_audit.json")
        assert audit["distinct_prefixes"] == 50 and not audit["cross_or_within_seed_collisions"]
        nrows = 0
        windows = {}
        with z.open("all_run_metrics.csv") as stream:
            for r in csv.DictReader(io.TextIOWrapper(stream)):
                c,h,a,n = (int(r[key]) for key in ("c","h","a","n"))
                assert min(c,h,a) >= 0 and 0 < n and c+h <= a <= n
                assert math.isclose(float(r["utility"]), (c-int(r["beta"])*h)/n, abs_tol=1e-10)
                nrows += 1
                if r["beta"] == "2" and r["regime"] == "anchor" and r["gate"] == "B0":
                    windows[r["family"]] = windows.get(r["family"],0)+n
        assert nrows == complete["row_count"] == 558000
        assert set(windows) == {"LR","HGB","ET","RF"} and set(windows.values()) == {84750}
        return {"archive_sha256":archive_sha,"mode":provenance["mode"],
                "manifest_entries_verified":len(manifest),"shards_verified":len(receipts),
                "metric_records_checked":nrows,"windows_per_family":windows,
                "heldout_seed_groups":50,"cross_seed_prefix_collisions":0,
                "scope":"Internal evidence integrity only; source raw bytes and training not independently rerun."}
if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    args=p.parse_args()
    print(json.dumps(verify(args.archive),indent=2))
