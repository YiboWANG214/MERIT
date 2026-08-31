#!/usr/bin/env python3
"""
Convert trajectory JSONL files from the evaluation pipeline
into BIRD-INTERACT-1.0 submission format.
outputs/dual_ppo_claude-2/bird_interact_sql_react_100_turns_user_patience_6_rank0_pid3294.jsonl
Usage:
    python scripts/convert_to_submission.py \
        --input_dir ./outputs/dual_ppo_claude-2/ \
        --output /path/to/MERIT/submission_merit_claude-2.jsonl \
        --setting a-Interact

Input format:  one or more JSONL files produced by ExperimentWrapper
Output format: single JSONL file matching BIRD-INTERACT submission spec
"""

import argparse
import glob
import json
import os
import sys


def convert_episode(episode: dict) -> dict:
    """Convert a single episode dict into the submission schema."""
    instance_id = episode.get("instance_id", episode.get("idx", ""))
    model = episode.get("model", "unknown")
    user_simulator = episode.get("user_simulator", "unknown")

    prompt_flow = []
    for step in episode.get("interaction_history", []):
        entry = {
            "model": step.get("model", model),
            "user_simulator": step.get("user_simulator", user_simulator),
            "prompt": step.get("prompt", ""),
            "response": step.get("response", ""),
            "action": step.get("action", ""),
            "remaining_budget": step.get("remaining_budget", 0),
            "action_input_tokens": step.get("action_input_tokens", 0),
            "action_output_tokens": step.get("action_output_tokens", 0),
            "action_cost": step.get("action_cost", 0),
        }
        prompt_flow.append(entry)

    return {
        "instance_id": instance_id,
        "subtask_1_predicted_sql": episode.get("subtask_1_predicted_sql", []),
        "subtask_2_predicted_sql": episode.get("subtask_2_predicted_sql", []),
        # "debug_step_1": episode.get("debug_step_1", -1),
        # "debug_step_2": episode.get("debug_step_2", -1),
        "prompt_flow": prompt_flow,
    }


def main():
    parser = argparse.ArgumentParser(description="Convert trajectory logs to BIRD-INTERACT submission format")
    parser.add_argument("--input_dir", type=str, required=True,
                        help="Directory containing trajectory JSONL files")
    parser.add_argument("--input_file", type=str, default=None,
                        help="Single trajectory JSONL file (overrides --input_dir)")
    parser.add_argument("--output", type=str, default="submission.jsonl",
                        help="Output submission JSONL path")
    parser.add_argument("--setting", type=str, default="a-Interact",
                        choices=["a-Interact", "c-Interact"],
                        help="Evaluation setting (determines which fields to include)")
    args = parser.parse_args()

    if args.input_file:
        jsonl_files = [args.input_file]
    else:
        jsonl_files = sorted(glob.glob(os.path.join(args.input_dir, "*.jsonl")))
        if not jsonl_files:
            print(f"No JSONL files found in {args.input_dir}", file=sys.stderr)
            sys.exit(1)

    seen_ids = set()
    results = []

    for fpath in jsonl_files:
        with open(fpath, "r") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    episode = json.loads(line)
                except json.JSONDecodeError as e:
                    print(f"WARNING: Skipping malformed JSON at {fpath}:{line_num}: {e}",
                          file=sys.stderr)
                    continue

                converted = convert_episode(episode)
                iid = converted["instance_id"]

                if iid in seen_ids:
                    print(f"WARNING: Duplicate instance_id '{iid}' in {fpath}:{line_num}, keeping last",
                          file=sys.stderr)
                    results = [r for r in results if r["instance_id"] != iid]
                seen_ids.add(iid)

                if args.setting == "c-Interact":
                    for step in converted["prompt_flow"]:
                        step.pop("action", None)
                        step.pop("remaining_budget", None)
                        step.pop("action_input_tokens", None)
                        step.pop("action_output_tokens", None)
                        step.pop("action_cost", None)

                results.append(converted)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Converted {len(results)} episodes -> {args.output}")


if __name__ == "__main__":
    main()
