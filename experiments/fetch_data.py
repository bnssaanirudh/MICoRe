"""Download the project datasets into data/raw/ and write data/manifests/<name>.json.

Usage: python experiments/fetch_data.py [name ...]   (default: all)
Raw files are git-ignored; the manifests are committed.
"""
import datetime as dt
import sys
from pathlib import Path

from micore_fuse.data.manifest import build_manifest, fetch, safe_extract, write_json

ROOT = Path(__file__).resolve().parents[1]
RAW, MANIFESTS = ROOT / "data" / "raw", ROOT / "data" / "manifests"
LIU = "https://vehsys.gitlab-pages.liu.se/diagnostic_competition/competition"

DATASETS = {
    "chambers_lt_interventions_standard_v1": {
        "archive": "https://causalchamber.s3.eu-central-1.amazonaws.com/downloadables/lt_interventions_standard_v1.zip",
        "md5": "476664d024f88e8b7640998bb5e9ee33",  # published in the dataset README
        "size": 3909455,
        "source": "https://github.com/juangamella/causal-chamber/tree/main/datasets/lt_interventions_standard_v1",
        "citation": "Gamella, Peters, Buhlmann. Nature Machine Intelligence 7(1):107-118, 2025. doi:10.1038/s42256-024-00964-x",
    },
    "liuice_trainingdata_2027": {
        "archive": f"{LIU}/training_data/trainingdata_2027.zip",
        "md5": None,  # organisers publish no checksum; size checked, SHA-256 recorded
        "size": 61341355,
        "source": "https://vehsys.gitlab-pages.liu.se/diagnostic_competition/",
        "citation": "Jung et al. Control Engineering Practice 164:106427, 2025; Jung, Frisk, Krysander. arXiv:2408.13269, 2024",
    },
    "liuice_model": {
        "files": [f"{LIU}/model/engine_model.py", f"{LIU}/model/main.py"],
        "source": "https://vehsys.gitlab-pages.liu.se/diagnostic_competition/",
        "citation": "Organisers' Fault Diagnosis Toolbox model of the LiU-ICE air path",
    },
    "chambers_ground_truth": {
        "files": [
            "https://raw.githubusercontent.com/juangamella/causal-chamber-package/main/causalchamber/ground_truth/adjacencies/adjacency_lt_standard.csv"
        ],
        "source": "https://github.com/juangamella/causal-chamber-package (MIT); graph of Fig. 3a in the paper",
        "citation": "Gamella, Peters, Buhlmann. Nature Machine Intelligence 7(1):107-118, 2025. doi:10.1038/s42256-024-00964-x",
    },
    "tep_rieth2017": {  # Amendment 10 (D-043); public-domain dedication, MD5s and sizes from the Dataverse API
        "files": [
            {"url": f"https://dataverse.harvard.edu/api/access/datafile/{i}", "name": n, "md5": m, "size": b}
            for i, n, m, b in [
                (3031241, "TEP_FaultFree_Training.RData", "ec126484534331f85001d8c4ebce6d17", 24678017),
                (3031240, "TEP_FaultFree_Testing.RData", "38ad9810fc871026157086ae2c2f0ee9", 47327663),
                (3031242, "TEP_Faulty_Training.RData", "c5f594d54c47e620ff877feb58407fda", 494063194),
                (3031243, "TEP_Faulty_Testing.RData", "556bdb64c83021bc0c5f92e427753565", 836882037),
            ]
        ],
        "source": "https://doi.org/10.7910/DVN/6C3JR1 (public-domain dedication)",
        "citation": "Rieth, Amsel, Tran, Cook. Additional Tennessee Eastman Process Simulation Data for Anomaly Detection "
                    "Evaluation. Harvard Dataverse, V1, 2017. doi:10.7910/DVN/6C3JR1",
    },
}


def get(name, spec):
    out = RAW / name
    record = {k: spec[k] for k in ("source", "citation")}
    record["retrieved"] = dt.date.today().isoformat()
    if "archive" in spec:
        zpath = RAW / f"{name}.zip"
        record["archive"] = fetch(spec["archive"], zpath, md5=spec["md5"], size=spec["size"])
        safe_extract(zpath, out)
    else:
        record["downloads"] = [fetch(u["url"], out / u["name"], md5=u["md5"], size=u["size"]) if isinstance(u, dict)
                               else fetch(u, out / u.rsplit("/", 1)[-1]) for u in spec["files"]]
    record["files"] = build_manifest(out)
    write_json(MANIFESTS / f"{name}.json", record)
    print(f"{name}: {len(record['files'])} files")


if __name__ == "__main__":
    for n in sys.argv[1:] or DATASETS:
        get(n, DATASETS[n])
