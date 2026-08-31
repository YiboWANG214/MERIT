import argparse
import json
from collections import defaultdict
from typing import Dict, Any

import matplotlib.pyplot as plt
import re  # make sure this is imported at the top

# Statements that (in most systems) change data, schema, or persistent metadata.
# This is aimed at PostgreSQL-ish / common SQL, but works fine in general.
WRITE_START_KEYWORDS = {
    # Core DML
    "INSERT",
    "UPDATE",
    "DELETE",
    "MERGE",
    "REPLACE",     # MySQL/SQLite style upsert

    # DDL
    "CREATE",
    "ALTER",
    "DROP",
    "TRUNCATE",

    # Data loading / bulk operations
    "COPY",        # PostgreSQL COPY ... FROM
    "LOAD",        # e.g. LOAD DATA INFILE
    "IMPORT",

    # Materialized views / derived objects
    "REFRESH",     # REFRESH MATERIALIZED VIEW

    # Procedural / calls that often encapsulate writes
    "CALL",
    "EXEC",
    "EXECUTE",

    # Maintenance operations that mutate on-disk structures
    "VACUUM",
    "ANALYZE",
    "CLUSTER",
    "REINDEX",

    # Permissions / metadata (optional, but often considered "writes")
    "GRANT",
    "REVOKE",
    "COMMENT",
}


def load_dataset(path: str):
    """Load dataset jsonl into a list, where idx == line number."""
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data.append(json.loads(line))
    return data


def load_results(path: str) -> Dict[int, Dict[str, Any]]:
    """Load results jsonl, keyed by idx (last occurrence wins)."""
    results: Dict[int, Dict[str, Any]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if "idx" not in rec:
                continue
            results[int(rec["idx"])] = rec
    return results


def normalize_sql(sol_sql) -> str:
    """Convert sol_sql field into a single SQL string."""
    if sol_sql is None:
        return ""
    if isinstance(sol_sql, str):
        return sol_sql
    if isinstance(sol_sql, (list, tuple)):
        parts = []
        for x in sol_sql:
            if isinstance(x, str):
                parts.append(x)
        return "\n".join(parts)
    # Unknown type (just ignore)
    return ""


def has_write_operation(sql: str) -> bool:
    """
    Heuristic: detect if any statement in the SQL string is a 'write' operation.

    We:
    - split on ';' (multiple statements)
    - strip comments + whitespace
    - look at the *first keyword* of each statement
    - check it against WRITE_START_KEYWORDS
    """
    if not sql:
        return False

    # Handle multiple statements separated by ';'
    for raw_stmt in sql.split(";"):
        stmt = raw_stmt.strip()
        if not stmt:
            continue

        # Remove leading line comments and block comments naively
        # (good enough for gold SQL here)
        while True:
            stmt = stmt.lstrip()
            if stmt.startswith("--"):
                newline = stmt.find("\n")
                if newline == -1:
                    stmt = ""
                else:
                    stmt = stmt[newline + 1 :]
                continue
            if stmt.startswith("/*"):
                end = stmt.find("*/")
                if end == -1:
                    stmt = ""
                else:
                    stmt = stmt[end + 2 :]
                continue
            break

        stmt = stmt.strip()
        if not stmt:
            continue

        # Get first word (keyword)
        m = re.match(r"([A-Za-z]+)", stmt)
        if not m:
            continue
        first_word = m.group(1).upper()

        if first_word in WRITE_START_KEYWORDS:
            return True

    return False


def plot_difficulty_stats(diff_stats: Dict[str, Dict[str, Any]],
                          difficulty_order,
                          difficulty_rank,
                          plot_prefix: str):
    """Generate bar charts for difficulty-level stats and save as separate PNGs."""
    # Sort difficulties by rank descending (hardest first)
    ordered = [
        (diff, diff_stats[diff])
        for diff in sorted(diff_stats.keys(),
                           key=lambda d: difficulty_rank.get(d, -1),
                           reverse=True)
        if diff_stats[diff]["count"] > 0
    ]

    labels = [d for d, _ in ordered]
    success_rates = [
        st["solved"] / st["count"] if st["count"] > 0 else 0.0
        for _, st in ordered
    ]
    avg_rewards = [
        st["total_reward"] / st["count"] if st["count"] > 0 else 0.0
        for _, st in ordered
    ]
    avg_turns = [
        st["total_turns"] / st["count"] if st["count"] > 0 else 0.0
        for _, st in ordered
    ]

    # Success rate per difficulty
    plt.figure()
    plt.bar(labels, success_rates)
    plt.ylabel("Success rate")
    plt.title("Success rate by difficulty_tier")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(f"{plot_prefix}_difficulty_success.png")
    plt.close()

    # Avg turns per difficulty
    plt.figure()
    plt.bar(labels, avg_turns)
    plt.ylabel("Average turns")
    plt.title("Average turns by difficulty_tier")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(f"{plot_prefix}_difficulty_turns.png")
    plt.close()

    # Avg reward per difficulty
    plt.figure()
    plt.bar(labels, avg_rewards)
    plt.ylabel("Average reward")
    plt.title("Average reward by difficulty_tier")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(f"{plot_prefix}_difficulty_reward.png")
    plt.close()


def plot_write_read_stats(write_global: Dict[bool, Dict[str, Any]],
                          plot_prefix: str):
    """Generate bar charts comparing write-SQL vs read-only examples."""
    labels = ["Read-only", "Write-SQL"]
    stats_order = [False, True]

    success_rates = []
    avg_rewards = []
    avg_turns = []

    for key in stats_order:
        st = write_global[key]
        if st["count"] > 0:
            success_rates.append(st["solved"] / st["count"])
            avg_rewards.append(st["total_reward"] / st["count"])
            avg_turns.append(st["total_turns"] / st["count"])
        else:
            success_rates.append(0.0)
            avg_rewards.append(0.0)
            avg_turns.append(0.0)

    # Success rate
    plt.figure()
    plt.bar(labels, success_rates)
    plt.ylabel("Success rate")
    plt.title("Success rate: write-SQL vs read-only")
    plt.tight_layout()
    plt.savefig(f"{plot_prefix}_write_read_success.png")
    plt.close()

    # Success rate by phase (Phase 1 and Phase 2 for Read-only and Write-SQL)
    phase_labels = ["Read-only\nPhase 1", "Read-only\nPhase 2", "Write-SQL\nPhase 1", "Write-SQL\nPhase 2"]
    phase_rates = []
    for key in stats_order:
        st = write_global[key]
        if st["count"] > 0:
            phase_rates.append(st["phase1_solved"] / st["count"])
            phase_rates.append(st["phase2_solved"] / st["count"])
        else:
            phase_rates.append(0.0)
            phase_rates.append(0.0)
    plt.figure()
    plt.bar(phase_labels, phase_rates)
    plt.ylabel("Solved rate")
    plt.title("Solved rate by phase: write-SQL vs read-only")
    plt.tight_layout()
    plt.savefig(f"{plot_prefix}_write_read_phase_success.png")
    plt.close()

    # Avg turns
    plt.figure()
    plt.bar(labels, avg_turns)
    plt.ylabel("Average turns")
    plt.title("Average turns: write-SQL vs read-only")
    plt.tight_layout()
    plt.savefig(f"{plot_prefix}_write_read_turns.png")
    plt.close()

    # Avg reward
    plt.figure()
    plt.bar(labels, avg_rewards)
    plt.ylabel("Average reward")
    plt.title("Average reward: write-SQL vs read-only")
    plt.tight_layout()
    plt.savefig(f"{plot_prefix}_write_read_reward.png")
    plt.close()


def create_combined_figure(diff_stats: Dict[str, Dict[str, Any]],
                           difficulty_order,
                           difficulty_rank,
                           write_global: Dict[bool, Dict[str, Any]],
                           plot_prefix: str):
    """
    Create a single 2x4 figure with subplots:
    [0,0]: success by difficulty
    [0,1]: avg turns by difficulty
    [0,2]: avg reward by difficulty
    [0,3]: (empty placeholder for alignment)
    [1,0]: success write vs read
    [1,1]: avg turns write vs read
    [1,2]: avg reward write vs read
    [1,3]: success by phase (Read/Write x Phase1/Phase2)
    """
    # ----- Difficulty-based data -----
    ordered = [
        (diff, diff_stats[diff])
        for diff in sorted(diff_stats.keys(),
                           key=lambda d: difficulty_rank.get(d, -1),
                           reverse=True)
        if diff_stats[diff]["count"] > 0
    ]

    diff_labels = [d for d, _ in ordered]
    diff_success_rates = [
        st["solved"] / st["count"] if st["count"] > 0 else 0.0
        for _, st in ordered
    ]
    diff_avg_rewards = [
        st["total_reward"] / st["count"] if st["count"] > 0 else 0.0
        for _, st in ordered
    ]
    diff_avg_turns = [
        st["total_turns"] / st["count"] if st["count"] > 0 else 0.0
        for _, st in ordered
    ]

    # ----- Write vs read data -----
    wr_labels = ["Read-only", "Write-SQL"]
    wr_order = [False, True]

    wr_success_rates = []
    wr_avg_rewards = []
    wr_avg_turns = []

    for key in wr_order:
        st = write_global[key]
        if st["count"] > 0:
            wr_success_rates.append(st["solved"] / st["count"])
            wr_avg_rewards.append(st["total_reward"] / st["count"])
            wr_avg_turns.append(st["total_turns"] / st["count"])
        else:
            wr_success_rates.append(0.0)
            wr_avg_rewards.append(0.0)
            wr_avg_turns.append(0.0)

    # ----- Phase success (4 bars) -----
    phase_labels = ["Read-only\nPhase 1", "Read-only\nPhase 2", "Write-SQL\nPhase 1", "Write-SQL\nPhase 2"]
    phase_rates = []
    for key in wr_order:
        st = write_global[key]
        if st["count"] > 0:
            phase_rates.append(st["phase1_solved"] / st["count"])
            phase_rates.append(st["phase2_solved"] / st["count"])
        else:
            phase_rates.append(0.0)
            phase_rates.append(0.0)

    # ----- Create 2x4 subplots -----
    fig, axes = plt.subplots(2, 4, figsize=(22, 8))

    # Row 0: difficulty-based
    ax = axes[0, 0]
    ax.bar(diff_labels, diff_success_rates)
    ax.set_title("Success rate by difficulty")
    ax.set_ylabel("Success rate")
    ax.set_xticklabels(diff_labels, rotation=45, ha="right")

    ax = axes[0, 1]
    ax.bar(diff_labels, diff_avg_turns)
    ax.set_title("Avg turns by difficulty")
    ax.set_ylabel("Avg turns")
    ax.set_xticklabels(diff_labels, rotation=45, ha="right")

    ax = axes[0, 2]
    ax.bar(diff_labels, diff_avg_rewards)
    ax.set_title("Avg reward by difficulty")
    ax.set_ylabel("Avg reward")
    ax.set_xticklabels(diff_labels, rotation=45, ha="right")

    axes[0, 3].set_visible(False)

    # Row 1: write vs read
    ax = axes[1, 0]
    ax.bar(wr_labels, wr_success_rates)
    ax.set_title("Success rate: write vs read")
    ax.set_ylabel("Success rate")

    ax = axes[1, 1]
    ax.bar(wr_labels, wr_avg_turns)
    ax.set_title("Avg turns: write vs read")
    ax.set_ylabel("Avg turns")

    ax = axes[1, 2]
    ax.bar(wr_labels, wr_avg_rewards)
    ax.set_title("Avg reward: write vs read")
    ax.set_ylabel("Avg reward")

    ax = axes[1, 3]
    ax.bar(phase_labels, phase_rates)
    ax.set_title("Solved rate by phase: write vs read")
    ax.set_ylabel("Solved rate")

    fig.tight_layout()
    combined_path = f"{plot_prefix}_combined_2x4.png"
    fig.savefig(combined_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Combined 2x4 figure saved as '{combined_path}'")


def analyze(
    dataset_path: str,
    results_path: str,
    success_metric: str = "reward",
    success_threshold: float = 0.0,
    plot_prefix: str = "analysis",
):
    dataset = load_dataset(dataset_path)
    results = load_results(results_path)

    # difficulty_tier -> stats
    diff_stats: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {
            "count": 0,
            "solved": 0,
            "total_reward": 0.0,
            "total_turns": 0,

            "write_count": 0,
            "write_solved": 0,
            "write_phase1_solved": 0,
            "write_phase2_solved": 0,
            "write_total_reward": 0.0,
            "write_total_turns": 0,

            "read_count": 0,
            "read_solved": 0,
            "read_phase1_solved": 0,
            "read_phase2_solved": 0,
            "read_total_reward": 0.0,
            "read_total_turns": 0,
        }
    )

    # global write vs read stats (with phase 1 / phase 2)
    write_global = {
        True: {
            "count": 0, "solved": 0, "phase1_solved": 0, "phase2_solved": 0,
            "total_reward": 0.0, "total_turns": 0,
        },   # has write ops
        False: {
            "count": 0, "solved": 0, "phase1_solved": 0, "phase2_solved": 0,
            "total_reward": 0.0, "total_turns": 0,
        },  # read-only
    }

    missing_results = 0

    for idx, example in enumerate(dataset):
        if idx not in results:
            missing_results += 1
            continue

        res = results[idx]
        diff = example.get("difficulty_tier", "Unknown")
        sol_sql_raw = example.get("sol_sql")
        sql_text = normalize_sql(sol_sql_raw)
        is_write = has_write_operation(sql_text)

        reward = float(res.get("reward", 0.0))
        # Simple success notion: reward > threshold
        solved = reward > success_threshold

        # Phase completion from result (default False if not present)
        phase1_completed = bool(res.get("phase1_completed", False))
        phase2_completed = bool(res.get("phase2_completed", False))

        # Number of turns in this run
        turns = len(res.get("interaction_history", []))

        # Update difficulty-level stats
        ds = diff_stats[diff]
        ds["count"] += 1
        ds["total_reward"] += reward
        ds["total_turns"] += turns
        if solved:
            ds["solved"] += 1

        if is_write:
            ds["write_count"] += 1
            ds["write_total_reward"] += reward
            ds["write_total_turns"] += turns
            if solved:
                ds["write_solved"] += 1
            if phase1_completed:
                ds["write_phase1_solved"] += 1
            if phase2_completed:
                ds["write_phase2_solved"] += 1
        else:
            ds["read_count"] += 1
            ds["read_total_reward"] += reward
            ds["read_total_turns"] += turns
            if solved:
                ds["read_solved"] += 1
            if phase1_completed:
                ds["read_phase1_solved"] += 1
            if phase2_completed:
                ds["read_phase2_solved"] += 1

        # Update global write/read stats
        g = write_global[is_write]
        g["count"] += 1
        g["total_reward"] += reward
        g["total_turns"] += turns
        if solved:
            g["solved"] += 1
        if phase1_completed:
            g["phase1_solved"] += 1
        if phase2_completed:
            g["phase2_solved"] += 1

    # --- Print summary by difficulty ---
    print("=== Summary by difficulty_tier ===")

    # Define a custom difficulty order (from easiest to hardest)
    difficulty_order = ["Easy", "Simple", "Moderate", "Medium", "Hard", "Challenging"]
    difficulty_rank = {name: rank for rank, name in enumerate(difficulty_order)}

    # Sort by difficulty rank in *descending* order (hardest first)
    for diff, st in sorted(
        diff_stats.items(),
        key=lambda kv: difficulty_rank.get(kv[0], -1),  # unknown tiers go last
        reverse=True,
    ):
        if st["count"] == 0:
            continue
        overall_rate = st["solved"] / st["count"]
        avg_reward = st["total_reward"] / st["count"]
        avg_turns = st["total_turns"] / st["count"]

        print(f"\nDifficulty: {diff}")
        print(f"  Examples: {st['count']}")
        print(f"  Solved:   {st['solved']} ({overall_rate:.2%})")
        print(f"  Avg reward: {avg_reward:.3f}")
        print(f"  Avg turns (all): {avg_turns:.2f}")

        # Write-SQL within this difficulty
        if st["write_count"] > 0:
            write_rate = st["write_solved"] / st["write_count"]
            write_phase1_rate = st["write_phase1_solved"] / st["write_count"]
            write_phase2_rate = st["write_phase2_solved"] / st["write_count"]
            write_avg_reward = st["write_total_reward"] / st["write_count"]
            write_avg_turns = st["write_total_turns"] / st["write_count"]
            print(f"  Write-SQL examples: {st['write_count']}")
            print(f"    Solved:    {st['write_solved']} ({write_rate:.2%})")
            print(f"    Phase 1 solved: {st['write_phase1_solved']} ({write_phase1_rate:.2%})")
            print(f"    Phase 2 solved: {st['write_phase2_solved']} ({write_phase2_rate:.2%})")
            print(f"    Avg reward: {write_avg_reward:.3f}")
            print(f"    Avg turns:  {write_avg_turns:.2f}")
        else:
            print("  Write-SQL examples: 0")

        # Read-only within this difficulty
        if st["read_count"] > 0:
            read_rate = st["read_solved"] / st["read_count"]
            read_phase1_rate = st["read_phase1_solved"] / st["read_count"]
            read_phase2_rate = st["read_phase2_solved"] / st["read_count"]
            read_avg_reward = st["read_total_reward"] / st["read_count"]
            read_avg_turns = st["read_total_turns"] / st["read_count"]
            print(f"  Read-only examples: {st['read_count']}")
            print(f"    Solved:    {st['read_solved']} ({read_rate:.2%})")
            print(f"    Phase 1 solved: {st['read_phase1_solved']} ({read_phase1_rate:.2%})")
            print(f"    Phase 2 solved: {st['read_phase2_solved']} ({read_phase2_rate:.2%})")
            print(f"    Avg reward: {read_avg_reward:.3f}")
            print(f"    Avg turns:  {read_avg_turns:.2f}")
        else:
            print("  Read-only examples: 0")

    # --- Global write vs read comparison ---
    print("\n=== Global write vs read comparison ===")
    for is_write, st in write_global.items():
        label = "Write-SQL" if is_write else "Read-only"
        if st["count"] == 0:
            print(f"{label}: 0 examples")
            continue
        rate = st["solved"] / st["count"]
        phase1_rate = st["phase1_solved"] / st["count"]
        phase2_rate = st["phase2_solved"] / st["count"]
        avg_reward = st["total_reward"] / st["count"]
        avg_turns = st["total_turns"] / st["count"]
        print(f"{label}:")
        print(f"  Examples: {st['count']}")
        print(f"  Solved:   {st['solved']} ({rate:.2%})")
        print(f"  Phase 1 solved: {st['phase1_solved']} ({phase1_rate:.2%})")
        print(f"  Phase 2 solved: {st['phase2_solved']} ({phase2_rate:.2%})")
        print(f"  Avg reward: {avg_reward:.3f}")
        print(f"  Avg turns:  {avg_turns:.2f}")

    if missing_results:
        print(f"\nNote: {missing_results} dataset examples had no matching result record.")

    # --- Plots ---
    plot_difficulty_stats(diff_stats, difficulty_order, difficulty_rank, plot_prefix)
    plot_write_read_stats(write_global, plot_prefix)
    create_combined_figure(diff_stats, difficulty_order, difficulty_rank, write_global, plot_prefix)

    print(f"\nPlots saved as individual PNGs with prefix '{plot_prefix}_*.png'")
    print(f"Combined 2x4 figure (with phase breakdown) saved as '{plot_prefix}_combined_2x4.png'")


def main():
    parser = argparse.ArgumentParser(description="Analyze BIRD-Interact experiment results.")
    parser.add_argument(
        "--data_path",
        required=True,
        help="Path to the original dataset .jsonl file (same one you pass to --data_path in the experiment).",
    )
    parser.add_argument(
        "--results_path",
        required=True,
        help="Path to the experiment log .jsonl (the file ExperimentWrapper writes).",
    )
    parser.add_argument(
        "--success_metric",
        choices=["reward"],
        default="reward",
        help="Metric used to decide success (currently only 'reward' is supported).",
    )
    parser.add_argument(
        "--success_threshold",
        type=float,
        default=0.0,
        help="Threshold > which an example is considered 'solved' (default: reward > 0).",
    )
    parser.add_argument(
        "--plot_prefix",
        type=str,
        default="analysis",
        help="Prefix for saved plot image files (default: 'analysis').",
    )
    args = parser.parse_args()
    analyze(
        dataset_path=args.data_path,
        results_path=args.results_path,
        success_metric=args.success_metric,
        success_threshold=args.success_threshold,
        plot_prefix=args.plot_prefix,
    )


if __name__ == "__main__":
    main()
