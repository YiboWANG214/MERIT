import json
import random
from pathlib import Path
import argparse


RUBRIC_METRIC_KEYS = [
    "state_match",
    "actionability_value",
    "pattern_generalizability",
    "outcome_reliability",
    "clarity_for_agent",
    "confidence_in_assessment",
    "overall_utility",
]


def is_all_zero_empty_rubric(example: dict) -> bool:
    """
    Return True if the example's rubric has:
      - all scores == 0.0 (or 0)
      - all 'reason' fields empty
      - text_feedback fields empty

    Otherwise return False.

    If the structure is missing, treat it as NOT all-zero-empty (i.e. keep it).
    """
    rubric_root = example.get("rubric")
    if not isinstance(rubric_root, dict):
        return False

    rubric = rubric_root.get("rubric")
    text_feedback = rubric_root.get("text_feedback")

    if not isinstance(rubric, dict) or not isinstance(text_feedback, dict):
        return False

    # Check metric scores and reasons
    for key in RUBRIC_METRIC_KEYS:
        metric = rubric.get(key)
        if not isinstance(metric, dict):
            return False

        score = metric.get("score")
        reason = metric.get("reason", "")

        if score not in (0, 0.0):
            return False

        if isinstance(reason, str):
            if reason.strip() != "":
                return False
        elif reason not in ("", None):
            return False

    # Check text_feedback fields
    for field in ("one_sentence_summary", "how_to_use"):
        val = text_feedback.get(field, "")
        if isinstance(val, str):
            if val.strip() != "":
                return False
        elif val not in ("", None):
            return False

    return True


def iter_jsonl_files(input_dir: Path, pattern: str):
    """Yield JSONL file paths in a deterministic order, skipping combined output files."""
    for path in sorted(input_dir.glob(pattern)):
        if path.is_file() and "combined" not in path.name:
            yield path


def iter_valid_examples(input_dir: Path, pattern: str):
    """
    Stream over all JSONL files and yield only valid examples
    (i.e. those that do NOT have all-zero-empty rubrics).
    """
    for path in iter_jsonl_files(input_dir, pattern):
        print(f"Reading: {path}")
        with path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as e:
                    print(f"  Skipping invalid JSON in {path} line {line_no}: {e}")
                    continue

                if is_all_zero_empty_rubric(obj):
                    continue

                yield obj


def main():
    parser = argparse.ArgumentParser(
        description="Combine and split JSONL memory files, filtering out empty rubrics."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default="/path/to/MERIT/memory_bank/dual_memory4/",
        help="Directory containing the JSONL files.",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="*epoch1_step_step_reward*.jsonl",
        help="Glob pattern for input JSONL files.",
    )
    parser.add_argument(
        "--output-prefix",
        type=str,
        default="epoch1_step_step_reward_combined",
        help="Prefix for the two output JSONL files.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for splitting.",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.is_dir():
        raise ValueError(f"Input directory does not exist: {input_dir}")

    random.seed(args.seed)

    # -------- Pass 1: count valid examples --------
    print("Pass 1: counting valid examples...")
    total_valid = 0
    for _ in iter_valid_examples(input_dir, args.pattern):
        total_valid += 1

    print(f"Total valid examples after filtering: {total_valid}")

    if total_valid == 0:
        print("No valid examples found; nothing to write.")
        return

    # 10:10:80 split, ensure at least 1 example in each 10% file
    n_10a = max(1, total_valid // 10)
    n_10b = max(1, total_valid // 10)
    n_80 = total_valid - n_10a - n_10b

    print(f"Target 10% set A size : {n_10a}")
    print(f"Target 10% set B size : {n_10b}")
    print(f"Target 80% set size   : {n_80}")

    # -------- Pass 2: stream again and split --------
    print("Pass 2: streaming and splitting...")

    out_10a = input_dir / f"{args.output_prefix}_10pct_new.jsonl"
    out_10b = input_dir / f"{args.output_prefix}_10pct_2_new.jsonl"
    out_80  = input_dir / f"{args.output_prefix}_80pct_new.jsonl"

    remaining_a = n_10a
    remaining_b = n_10b
    remaining_c = n_80
    remaining_total = total_valid

    with (
        out_10a.open("w", encoding="utf-8") as fa,
        out_10b.open("w", encoding="utf-8") as fb,
        out_80.open("w", encoding="utf-8") as fc,
    ):
        for ex in iter_valid_examples(input_dir, args.pattern):
            # Multinomial probability trick: assign each example to a bucket
            # with probability proportional to how many slots remain in that
            # bucket, guaranteeing exact final counts while staying random.
            r = random.random() * remaining_total
            if r < remaining_a:
                json.dump(ex, fa, ensure_ascii=False)
                fa.write("\n")
                remaining_a -= 1
            elif r < remaining_a + remaining_b:
                json.dump(ex, fb, ensure_ascii=False)
                fb.write("\n")
                remaining_b -= 1
            else:
                json.dump(ex, fc, ensure_ascii=False)
                fc.write("\n")
                remaining_c -= 1

            remaining_total -= 1

    print(f"Wrote ~10% (A) to {out_10a}")
    print(f"Wrote ~10% (B) to {out_10b}")
    print(f"Wrote ~80%     to {out_80}")


if __name__ == "__main__":
    main()