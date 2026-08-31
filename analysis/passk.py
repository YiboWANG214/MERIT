import json
import math
import glob
from collections import defaultdict

def estimate_pass_at_k(n, c, k):
    """
    Unbiased estimator for pass@k.
    Calculates 1 - (Combination(n-c, k) / Combination(n, k))
    """
    if n < k: return 0.0
    if c == 0: return 0.0
    if c == n: return 1.0
    prob_all_fail = math.comb(n - c, k) / math.comb(n, k)
    return 1.0 - prob_all_fail

def main():
    # ---------------------------------------------------------
    # CONFIGURATION
    # ---------------------------------------------------------
    input_pattern = "memory_bank/dual_memory_prm_final6_passk/ppo_learned_memories_inference_p*.jsonl"
    max_k = 5
    # ---------------------------------------------------------

    input_files = sorted(glob.glob(input_pattern))
    if not input_files:
        print(f"Error: No files matched pattern {input_pattern}")
        return

    print(f"Found {len(input_files)} shard files:")
    for f in input_files:
        print(f"  {f}")

    grouped_data = defaultdict(list)
    
    for input_file in input_files:
        with open(input_file, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip(): continue
                record = json.loads(line)
                idx = record.get('idx')
                if idx is not None:
                    grouped_data[idx].append(record)

    total_problems = len(grouped_data)
    print(f"Loaded {total_problems} unique examples.")

    sum_pass_k_p1 = {k: 0.0 for k in range(1, max_k + 1)} 
    sum_pass_k_p2 = {k: 0.0 for k in range(1, max_k + 1)}

    for idx, records in grouped_data.items():
        n = len(records)
        
        # --- FIXED LOGIC HERE ---
        # Phase 2 (Success): Strictly is_positive
        c_p2 = sum(1 for r in records if r.get('is_positive', False))
        
        # Phase 1 (Partial): Inclusive (Partial OR Fully Solved)
        # We count it if it is marked partial OR if it was fully solved
        c_p1 = sum(1 for r in records if r.get('is_partial_positive', False) or r.get('is_positive', False))

        for k in range(1, max_k + 1):
            if n >= k:
                sum_pass_k_p1[k] += estimate_pass_at_k(n, c_p1, k)
                sum_pass_k_p2[k] += estimate_pass_at_k(n, c_p2, k)

    print("\n" + "="*40)
    print(f"PASS@K RESULTS (N={total_problems})")
    print("="*40)

    print("\n--- Pass@K (Phase 1: Partial/Planning) ---")
    for k in range(1, max_k + 1):
        score = (sum_pass_k_p1[k] / total_problems) * 100
        print(f"  k={k}: {score:.2f}%")

    print("\n--- Pass@K (Phase 2: Success/Solved) ---")
    for k in range(1, max_k + 1):
        score = (sum_pass_k_p2[k] / total_problems) * 100
        print(f"  k={k}: {score:.2f}%")
    print("="*40)

if __name__ == "__main__":
    main()