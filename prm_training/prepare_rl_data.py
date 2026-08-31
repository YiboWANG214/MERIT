# prepare_rl_data.py
import json
from pathlib import Path

import pandas as pd

from utils import load_prm_jsonl, train_val_split, build_prm_chat_messages


def build_rl_df(jsonl_path: str | Path, data_source: str = "prm_rubric") -> pd.DataFrame:
    examples = load_prm_jsonl(jsonl_path)
    rows = []

    for idx, ex in enumerate(examples):
        prompt_messages = build_prm_chat_messages(ex.state_text, ex.memory_text)

        gt_str = json.dumps(ex.rubric_obj, ensure_ascii=False)

        rows.append(
            {
                "data_source": data_source,
                "prompt": prompt_messages,  # list[{"role","content"}]
                "ability": "reasoning",
                "reward_model": {
                    "style": "rule",
                    "ground_truth": gt_str,
                },
                "extra_info": {
                    "idx": idx,
                },
            }
        )

    return pd.DataFrame(rows)


if __name__ == "__main__":
    JSONL_PATH = "./memory_bank/dual_memory4/epoch1_step_step_reward_combined_80pct_new.jsonl"
    OUT_DIR = Path("data/rl_new")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = build_rl_df(JSONL_PATH, data_source="prm_rubric")
    train_rows, val_rows = train_val_split(df.to_dict("records"), val_ratio=0.1, seed=42)

    train_df = pd.DataFrame(train_rows)
    val_df = pd.DataFrame(val_rows)

    train_path = OUT_DIR / "train.parquet"
    val_path = OUT_DIR / "val.parquet"

    train_df.to_parquet(train_path, index=False)
    val_df.to_parquet(val_path, index=False)

    print(f"[RL DATA] Wrote train RL parquet to {train_path}")
    print(f"[RL DATA] Wrote val RL parquet to   {val_path}")