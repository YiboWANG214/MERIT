# sft_train.py
import argparse
from dataclasses import dataclass
from typing import Dict, List, Any
import os

import torch
from torch.utils.data import Dataset

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
)

from utils import load_prm_jsonl, train_val_split
from utils import load_prm_jsonl, train_val_split, make_sft_examples_with_chat_template

@dataclass
class TokenizedExample:
    input_ids: List[int]
    attention_mask: List[int]
    labels: List[int]


class PRMSFTDataset(Dataset):
    """
    Dataset where each example is:
      input_ids  = [prompt_tokens_truncated] + ["\n"] + [target_json_tokens]
      labels     = [-100 for prompt + "\n"] + [target_json_tokens]
    We keep the full JSON target whenever possible and only truncate the prompt
    if (prompt + sep + target) exceeds max_length.

    If the JSON target itself is longer than max_length (very unlikely here),
    we skip that example entirely to avoid training on corrupted JSON.
    """

    def __init__(
        self,
        pairs: List[Dict[str, str]],
        tokenizer,
        max_length: int = 2048,
    ):
        self.examples: List[TokenizedExample] = []
        self.tokenizer = tokenizer
        self.max_length = max_length

        # We'll insert a single newline between prompt and target.
        self.sep_ids: List[int] = tokenizer(
            "\n",
            add_special_tokens=False,
        )["input_ids"]

        skipped_long_targets = 0

        for ex in pairs:
            prompt = ex["prompt"]
            target = ex["target"]

            # 1) Tokenize prompt and target separately (no truncation here).
            prompt_ids = tokenizer(
                prompt,
                add_special_tokens=False,
            )["input_ids"]

            target_ids = tokenizer(
                target,
                add_special_tokens=False,
            )["input_ids"] + [tokenizer.eos_token_id]

            # 2) Check if target + sep already exceeds max_length.
            #    If so, we skip this example to avoid chopping JSON.
            min_needed_for_target = len(self.sep_ids) + len(target_ids)
            if min_needed_for_target > max_length:
                skipped_long_targets += 1
                continue

            # 3) Compute how many prompt tokens we can keep.
            max_prompt_len = max_length - min_needed_for_target
            if len(prompt_ids) > max_prompt_len:
                # Keep only the *last* max_prompt_len tokens of the prompt.
                prompt_ids = prompt_ids[-max_prompt_len:]

            # 4) Build final sequence: [prompt] + [sep] + [target]
            input_ids = prompt_ids + self.sep_ids + target_ids
            attention_mask = [1] * len(input_ids)

            # 5) Labels: ignore loss on prompt + sep, train only on target tokens.
            labels = (
                [-100] * len(prompt_ids)
                + [-100] * len(self.sep_ids)
                + target_ids
            )

            assert len(input_ids) == len(labels) == len(attention_mask)
            assert len(input_ids) <= max_length

            self.examples.append(
                TokenizedExample(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
            )

        if skipped_long_targets > 0:
            print(
                f"[PRMSFTDataset] Skipped {skipped_long_targets} examples "
                f"because target JSON length exceeded max_length={max_length}."
            )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        ex = self.examples[idx]
        return {
            "input_ids": ex.input_ids,           # Removed torch.tensor()
            "attention_mask": ex.attention_mask, # Removed torch.tensor()
            "labels": ex.labels,                 # Removed torch.tensor()
        }


def parse_args():
    parser = argparse.ArgumentParser(description="PRM SFT training script")

    parser.add_argument(
        "--jsonl_path",
        type=str,
        required=True,
        help="Path to your PRM JSONL dataset.",
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        help="Base model for SFT.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./prm_sft_ckpt",
        help="Where to save the SFT checkpoint.",
    )
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--train_batch_size", type=int, default=1)
    parser.add_argument("--eval_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--weight_decay", type=float, default=0.01)

    return parser.parse_args()


def main():
    args = parse_args()

    # --- WANDB SETUP ---
    # Give your project a recognizable name in the wandb dashboard
    os.environ["WANDB_PROJECT"] = "prm_sft_training"
    # Optional: Log the name of the base model as part of the run name
    os.environ["WANDB_NAME"] = f"sft-{args.model_name_or_path.split('/')[-1]}"
    # -------------------

    # 1) Load raw examples
    raw_examples = load_prm_jsonl(args.jsonl_path)
    train_raw, val_raw = train_val_split(raw_examples, val_ratio=0.1, seed=42)

    # 2) Load tokenizer & model (we need tokenizer for apply_chat_template)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        use_fast=False,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
        dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    model.resize_token_embeddings(len(tokenizer))

    # 3) Convert to prompt/target pairs using chat template
    train_pairs = make_sft_examples_with_chat_template(train_raw, tokenizer)
    val_pairs = make_sft_examples_with_chat_template(val_raw, tokenizer)

    # 4) Build datasets
    train_dataset = PRMSFTDataset(
        train_pairs,
        tokenizer=tokenizer,
        max_length=args.max_length,
    )
    eval_dataset = PRMSFTDataset(
        val_pairs,
        tokenizer=tokenizer,
        max_length=args.max_length,
    )

    # 5) Data collator
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model, # Passing the model is optional but helps set padding defaults
        padding=True,
        label_pad_token_id=-100, # Ensures labels are padded with -100
        return_tensors="pt"
    )
    
    # 6) TrainingArguments & Trainer
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        logging_steps=10,
        
        # --- EVAL & SAVE LOGIC ---
        eval_strategy="steps",             # Evaluate every 'eval_steps'
        eval_steps=20,                   # Must match save_steps
        save_strategy="steps",             # Save every 'save_steps'
        save_steps=20,                   
        load_best_model_at_end=True,       # Loads the best checkpoint at the end
        metric_for_best_model="eval_loss", # Evaluates "best" based on validation loss
        greater_is_better=False,           # Lower loss = better model
        # -------------------------
        
        save_total_limit=3, # Keeps the best model + the 2 most recent checkpoints
        bf16=torch.cuda.is_available(),
        report_to="wandb", # Changed from [] to "wandb"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"[SFT] Finished training, checkpoint saved to {args.output_dir}")


if __name__ == "__main__":
    main()