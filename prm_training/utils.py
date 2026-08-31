# utils.py
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
import os
import sys

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.memory.step_memory_reward_utils import STEP_MEMORY_RUBRIC_SYSTEM_PROMPT as RUBRIC_SYSTEM_PROMPT

def build_prm_prompt(state_text: str, memory_text: str) -> str:
    """
    Build the full textual prompt given CURRENT_STATE and CANDIDATE_MEMORY_STEP.

    This is used consistently for SFT and RL (Verl).
    """
    state_text = state_text.strip()
    memory_text = memory_text.strip()

    return (
        RUBRIC_SYSTEM_PROMPT.strip()
        + "\n\nCURRENT_STATE:\n"
        + state_text
        + "\n\nCANDIDATE_MEMORY_STEP:\n"
        + memory_text
        + "\n\nYou must now respond with a SINGLE JSON object and nothing else."
    )


def build_prm_chat_messages(
    state_text: str,
    memory_text: str,
) -> list[dict]:
    """
    Build a Qwen-style chat conversation that mirrors what you did with the
    closed-source judge: system = rubric instructions, user = state + memory.

    We'll later convert this to a text prompt with tokenizer.apply_chat_template().
    """
    state_text = state_text.strip()
    memory_text = memory_text.strip()

    # User message content: CURRENT_STATE + CANDIDATE_MEMORY_STEP + reminder
    user_content = (
        "[CURRENT_STATE]\n"
        + state_text
        + "\n\n[CANDIDATE_MEMORY_STEP]\n"
        + memory_text
        + "\n\nYour job: evaluate how useful this past step is as guidance or "
          "warning for the CURRENT_STATE, using the rubric described above.\n"
          "For each principle, return a score in [0, 5] and a one-sentence reason.\n"
          "Return ONLY the JSON object, with the exact schema specified."
    )

    messages = [
        {"role": "system", "content": RUBRIC_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    return messages


@dataclass
class PRMExample:
    state_text: str
    memory_text: str
    rubric_obj: Dict[str, Any]


def load_prm_jsonl(path: str | Path) -> List[PRMExample]:
    """
    Load your PRM JSONL dataset.

    Expects each line to look like the example you showed, with keys:
      - 'state_text': string version of CURRENT_STATE
      - 'memory_text': string version of CANDIDATE_MEMORY_STEP
      - 'rubric': the teacher JSON object (with keys rubric/binary_flags/text_feedback)
    """
    path = Path(path)
    examples: List[PRMExample] = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)

            # Fall back to building from 'state'/'memory' if needed.
            state_text = rec.get("state_text")
            memory_text = rec.get("memory_text")

            if state_text is None and "state" in rec:
                # Very simple reconstruction fallback.
                state_text = json.dumps(rec["state"], ensure_ascii=False, indent=2)
            if memory_text is None and "memory" in rec:
                memory_text = json.dumps(rec["memory"], ensure_ascii=False, indent=2)

            rubric_obj = rec["rubric"]  # teacher output

            examples.append(
                PRMExample(
                    state_text=state_text,
                    memory_text=memory_text,
                    rubric_obj=rubric_obj,
                )
            )

    return examples


def train_val_split(
    items: List[Any],
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[Any], List[Any]]:
    """
    Random train/validation split.
    """
    rng = random.Random(seed)
    idxs = list(range(len(items)))
    rng.shuffle(idxs)

    val_size = int(len(items) * val_ratio)
    val_idxs = set(idxs[:val_size])

    train = [items[i] for i in idxs if i not in val_idxs]
    val = [items[i] for i in idxs if i in val_idxs]
    return train, val


def make_sft_examples(
    examples: List[PRMExample],
) -> List[Dict[str, str]]:
    """
    Turn PRMExample objects into SFT training pairs:
      - 'prompt': full instruction + state/memory
      - 'target': EXACT teacher JSON string.
    """
    out: List[Dict[str, str]] = []
    for ex in examples:
        prompt = build_prm_prompt(ex.state_text, ex.memory_text)
        target = json.dumps(ex.rubric_obj, ensure_ascii=False)
        out.append({"prompt": prompt, "target": target})
    return out

def make_sft_examples_with_chat_template(
    examples: list[PRMExample],
    tokenizer,
) -> list[dict[str, str]]:
    """
    Turn PRMExample objects into SFT training pairs using Qwen's chat template.

    For each example:
      - Build chat messages: system (rubric) + user (state/memory).
      - Convert to a single prompt string with tokenizer.apply_chat_template(...).
      - The model then generates ONLY the JSON rubric as the assistant's response.

    Returned items have:
      - 'prompt': fully-rendered chat text (including assistant header).
      - 'target': teacher JSON string.
    """
    out: list[dict[str, str]] = []

    for ex in examples:
        messages = build_prm_chat_messages(ex.state_text, ex.memory_text)

        # Use Qwen / DeepSeek's chat template to build the prompt text.
        # This adds the right special tokens and the assistant "header".
        prompt_text: str = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,  # leave the assistant turn open for generation
        )

        target_json = json.dumps(ex.rubric_obj, ensure_ascii=False)

        out.append(
            {
                "prompt": prompt_text,
                "target": target_json,
            }
        )

    return out

def make_verl_parquet(
    examples: List[PRMExample],
    out_path: str | Path,
    data_source: str = "prm_rubric",
) -> None:
    """
    Prepare a Parquet file for Verl PPO/GRPO training.

    Columns:
      - 'prompt': text fed to the policy
      - 'ground_truth': teacher JSON string
      - 'data_source': dataset tag for reward_fn dispatch
    """
    rows: List[Dict[str, Any]] = []
    for ex in examples:
        prompt = build_prm_prompt(ex.state_text, ex.memory_text)
        gt = json.dumps(ex.rubric_obj, ensure_ascii=False)
        rows.append(
            {
                "prompt": prompt,
                "ground_truth": gt,
                "data_source": data_source,
            }
        )

    df = pd.DataFrame(rows)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"[utils] Wrote Verl RL data to {out_path}")

def make_verl_parquet_with_chat_template(
    examples: list[PRMExample],
    out_path: str | Path,
    tokenizer,
    data_source: str = "prm_rubric",
) -> None:
    """
    Prepare a Parquet file for Verl PPO/GRPO training, using the same chat
    template format as SFT.
    """
    rows: list[dict[str, Any]] = []
    for ex in examples:
        messages = build_prm_chat_messages(ex.state_text, ex.memory_text)
        prompt_text: str = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        gt = json.dumps(ex.rubric_obj, ensure_ascii=False)
        rows.append(
            {
                "prompt": prompt_text,
                "ground_truth": gt,
                "data_source": data_source,
            }
        )

    df = pd.DataFrame(rows)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    print(f"[utils] Wrote Verl RL data (chat template) to {out_path}")