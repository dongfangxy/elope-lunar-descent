from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.validation.submission import (
    blend_submissions,
    expected_submission_lengths,
    load_submission,
    validate_submission,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sub-a", type=Path, required=True)
    parser.add_argument("--sub-b", type=Path, required=True)
    parser.add_argument("--weight-a", type=float, default=0.5)
    parser.add_argument("--test-dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/submission_ensemble.json"))
    args = parser.parse_args()

    output_resolved = args.output.resolve()
    if output_resolved in {args.sub_a.resolve(), args.sub_b.resolve()}:
        raise ValueError("output path must not overwrite an input submission")

    submission_a = load_submission(args.sub_a)
    submission_b = load_submission(args.sub_b)
    merged = blend_submissions(submission_a, submission_b, args.weight_a)

    if args.test_dir is not None:
        expected_lengths = expected_submission_lengths(args.test_dir)
        validated_lengths = validate_submission(merged, expected_lengths)
    else:
        validated_lengths = validate_submission(merged)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(merged, ensure_ascii=False), encoding="utf-8")
    print(f"saved={args.output}")
    print(f"sequences={len(validated_lengths)}")
    print(f"timestamps={sum(validated_lengths.values())}")


if __name__ == "__main__":
    main()
