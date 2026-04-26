from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check metrics.json files for required and forbidden fields.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--required-fields", nargs="*", default=[])
    parser.add_argument("--forbidden-fields", nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    files = sorted(args.input_dir.rglob("metrics.json"))
    missing: list[dict] = []
    forbidden: list[dict] = []
    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        for field in args.required_fields:
            if field not in payload:
                missing.append({"file": str(path), "field": field})
        for field in args.forbidden_fields:
            if field in payload:
                forbidden.append({"file": str(path), "field": field})
    result = {
        "input_dir": str(args.input_dir),
        "num_files": len(files),
        "num_missing": len(missing),
        "num_forbidden": len(forbidden),
        "missing": missing,
        "forbidden": forbidden,
        "passed": bool(files) and not missing and not forbidden,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if missing or forbidden or not files:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
