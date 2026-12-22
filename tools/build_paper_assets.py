"""Export paper tables/figures from frozen JSON; this is not an experiment."""
import argparse
from pathlib import Path

from micore_fuse.reporting import write_assets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("paper/assets"))
    parser.add_argument("--no-figures", action="store_true", help="CSV/Markdown only; no matplotlib required")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    tables = write_assets(root, args.output, figures=not args.no_figures)
    print(f"Exported {sum(map(len, tables.values()))} rows to {args.output.resolve()}")


if __name__ == "__main__":
    main()
