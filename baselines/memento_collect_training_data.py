"""
Collect Memento-style training data from inference run logs.

After running an inference experiment with run_experiment_ray.sh, the result
JSONL now contains two new fields per episode:
  - ambiguous_query: the query the agent was solving
  - retrieved_memories_metadata: list of dicts describing each retrieved memory

This script reads those logs and produces training_data.jsonl for the Memento
parametric retriever, following the exact same labeling strategy as Memento:

  For each (query, retrieved_case) pair:
    truth_label = 1 if the episode succeeded (phase1 or phase2 completed)
    truth_label = 0 otherwise

This captures: "when the retriever picked this case for this query, did things
work out?" — a noisy but causal signal, same as Memento's paper.

IMPORTANT: The memory bank's query field may be corrupted (agent's first thought
instead of the actual amb_user_query). Use --data_path to look up the correct
query by memory idx (line number in the dataset).

Usage:
  python baselines/memento_collect_training_data.py \
    --log_files "outputs/bm25_lite/*/bird_interact_sql_*.jsonl" \
    --data_path data/bird-interact-lite/bird_interact_data_7000_auto_diverse_llm.jsonl \
    --output_dir memory_bank/memento/
"""

import argparse
import json
import os
import glob
from typing import Dict, Optional


def load_dataset_queries(data_path: str) -> Dict[int, str]:
    """Build idx -> amb_user_query lookup from the dataset JSONL."""
    lookup = {}
    with open(data_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            record = json.loads(line)
            lookup[i] = record.get("amb_user_query", "")
    return lookup


def format_case_text(mem_meta: dict, real_query: str) -> str:
    """Build compact case text from retrieved memory metadata.
    Uses the real query from the dataset instead of the potentially
    corrupted query field in the memory metadata."""
    parts = [real_query]
    strategies = mem_meta.get("success_strategies", [])
    if strategies:
        parts.append("Strategies: " + "; ".join(strategies))
    failures = mem_meta.get("failure_reasons", [])
    if failures:
        parts.append("Failures: " + "; ".join(failures))
    insights = mem_meta.get("key_insights", "")
    if insights:
        parts.append("Insights: " + str(insights))
    return "\n".join(parts)


def format_plan_text(mem_meta: dict) -> Optional[str]:
    """Memento expects a plan field. We use insights + strategies as a summary."""
    insights = mem_meta.get("key_insights", "")
    strategies = mem_meta.get("success_strategies", [])
    if not insights and not strategies:
        return None
    parts = []
    if strategies:
        for i, s in enumerate(strategies[:5], 1):
            parts.append(f"{i}. {s}")
    if insights:
        parts.append(str(insights))
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser(
        description="Collect Memento training data from enriched inference logs."
    )
    parser.add_argument("--log_files", nargs="+", required=True,
                        help="Paths to inference JSONL logs (supports glob patterns)")
    parser.add_argument("--data_path", required=True,
                        help="Path to dataset JSONL for looking up correct queries by idx")
    parser.add_argument("--output_dir", required=True,
                        help="Output directory for training_data.jsonl")
    parser.add_argument("--min_memories", type=int, default=1,
                        help="Skip episodes with fewer than this many retrieved memories")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load dataset for idx -> real query lookup
    print(f"Loading dataset from {args.data_path}...")
    idx_to_query = load_dataset_queries(args.data_path)
    print(f"  {len(idx_to_query)} entries loaded")

    # Load all log entries
    all_results = []
    expanded_paths = []
    for pattern in args.log_files:
        expanded_paths.extend(glob.glob(pattern))

    if not expanded_paths:
        print(f"ERROR: No files matched patterns: {args.log_files}")
        return

    for path in sorted(set(expanded_paths)):
        count = 0
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    all_results.append(record)
                    count += 1
                except json.JSONDecodeError:
                    continue
        print(f"  Loaded {count} episodes from {path}")

    print(f"Total episodes loaded: {len(all_results)}")

    # Filter to episodes with retrieved memory metadata
    episodes_with_memory = [
        r for r in all_results
        if r.get("retrieved_memories_metadata")
        and r.get("ambiguous_query")
        and len(r["retrieved_memories_metadata"]) >= args.min_memories
    ]
    episodes_without = len(all_results) - len(episodes_with_memory)
    print(f"Episodes with memory metadata: {len(episodes_with_memory)}")
    if episodes_without > 0:
        print(f"  Skipped {episodes_without} episodes without memory metadata "
              f"(used default demo or errored)")

    if not episodes_with_memory:
        print("ERROR: No episodes have retrieved_memories_metadata. "
              "Make sure you ran inference with the updated ray inference script.")
        return

    # Generate training pairs
    training_path = os.path.join(args.output_dir, "training_data.jsonl")
    pair_count = 0
    pos_label = 0
    neg_label = 0
    skipped_no_idx = 0
    skipped_self = 0

    with open(training_path, "w") as f:
        for result in episodes_with_memory:
            query = result["ambiguous_query"]
            episode_succeeded = (
                result.get("phase1_completed", False)
                or result.get("phase2_completed", False)
            )
            episode_reward = result.get("reward", 0)

            for mem_meta in result["retrieved_memories_metadata"]:
                mem_idx = mem_meta.get("idx")
                if mem_idx is None:
                    skipped_no_idx += 1
                    continue

                # Look up the REAL query for this memory from the dataset
                real_mem_query = idx_to_query.get(mem_idx, "")
                if not real_mem_query:
                    skipped_no_idx += 1
                    continue

                # Skip self-retrieval
                if real_mem_query.strip() == query.strip():
                    skipped_self += 1
                    continue

                case_text = format_case_text(mem_meta, real_mem_query)
                plan_text = format_plan_text(mem_meta)

                entry = {
                    "query": query,
                    "case": case_text,
                    "plan": plan_text,
                    "case_label": "positive" if mem_meta.get("is_positive") else "negative",
                    "truth_label": 1 if episode_succeeded else 0,
                    "episode_reward": episode_reward,
                    "memory_idx": mem_idx,
                }
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                pair_count += 1
                if episode_succeeded:
                    pos_label += 1
                else:
                    neg_label += 1

    print(f"\nWrote {pair_count} training pairs to {training_path}")
    print(f"  truth_label=1 (episode succeeded): {pos_label}")
    print(f"  truth_label=0 (episode failed):    {neg_label}")
    if pair_count > 0:
        print(f"  Positive ratio: {100*pos_label/pair_count:.1f}%")
    if skipped_no_idx > 0:
        print(f"  Skipped (no idx or not in dataset): {skipped_no_idx}")
    if skipped_self > 0:
        print(f"  Skipped (self-retrieval): {skipped_self}")

    print(f"\n{'='*60}")
    print("Next steps:")
    print(f"  1. Train the Memento retriever:")
    print(f"     cd /path/to/Memento/memory")
    print(f"     python train_memory_retriever.py \\")
    print(f"       --train {os.path.abspath(training_path)} \\")
    print(f"       --output_dir /path/to/checkpoints/memento/ckpts \\")
    print(f"       --use_plan --val_ratio 0.1 --batch_size 32 \\")
    print(f"       --lr 2e-5 --epochs 10 --save_best")
    print(f"  2. Run inference with the trained retriever:")
    print(f"     bash run_experiment_ray.sh \\")
    print(f"       --memory_retrieval=memento \\")
    print(f"       --memento_model_path=/path/to/checkpoints/memento/ckpts/best.pt \\")
    print(f"       --memory_file=memory_bank/agent_bm25/memory_lite.json")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
