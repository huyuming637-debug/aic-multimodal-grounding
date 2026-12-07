"""Print model assignment and modality triggers without starting inference."""
import argparse
import json
from pathlib import Path

from . import build_routes, classify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queries", type=Path)
    parser.add_argument("--per-query", action="store_true")
    args = parser.parse_args()
    queries = json.loads(args.queries.read_text(encoding="utf-8-sig"))
    if args.per_query:
        report = {key: classify(row["query"]) for key, row in queries.items()}
    else:
        report = {name: len(keys) for name, keys in build_routes(queries).items()}
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
