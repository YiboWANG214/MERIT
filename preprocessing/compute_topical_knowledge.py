"""
Compute model-specific topical knowledge p_M(t) from zero-shot inference results.

This implements the TopicK paper's Equation 5:
    p_M(t) = sum_d [ t_hat(d,t) * correct(d) ] / sum_d [ t_hat(d,t) ]

where:
    t_hat(d,t) = MLP-predicted topic distribution for example d
    correct(d) = 1 if the LLM solved example d in zero-shot, 0 otherwise

The result is a per-topic score in [0,1] measuring how well the specific LLM
handles each topic.  Higher = the model already knows this topic well (less
useful as a demonstration), lower = the model struggles (more useful).

Usage:
    python compute_topical_knowledge.py \
        --artifact_dir topick_artifacts \
        --results_jsonl outputs/zero_shot/results.jsonl \
        --data_path data/bird-interact-lite/bird_interact_data.jsonl

This overwrites topick_artifacts/topic_knowledge.pkl with the model-specific
version.  The old frequency-based file is backed up as topic_knowledge_freq.pkl.
"""

import argparse
import json
import os
import pickle
import shutil

import numpy as np
import torch
import torch.nn as nn


class _TopicPredictor(nn.Module):
    def __init__(self, topic_emb_tensor):
        super().__init__()
        self.topic_emb = nn.Parameter(topic_emb_tensor, requires_grad=False)
        dim = topic_emb_tensor.shape[1]
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim), nn.ReLU(),
            nn.Linear(dim, dim), nn.ReLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x):
        return torch.mm(self.mlp(x), self.topic_emb.T)


def load_pkl(artifact_dir, name):
    path = os.path.join(artifact_dir, name)
    with open(path, "rb") as f:
        return pickle.load(f)


def save_pkl(obj, artifact_dir, name):
    path = os.path.join(artifact_dir, name)
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  Saved {path}")


def main():
    parser = argparse.ArgumentParser(
        description="Compute model-specific topical knowledge from zero-shot results"
    )
    parser.add_argument("--artifact_dir", type=str, required=True,
                        help="Directory with TopicK artifacts from preprocess_topick.py")
    parser.add_argument("--results_jsonl", type=str, required=True,
                        help="JSONL file from a zero-shot experiment run")
    parser.add_argument("--data_path", type=str, required=True,
                        help="Original bird_interact_data.jsonl (to align indices)")
    parser.add_argument("--success_mode", type=str, default="phase_mean",
                        choices=["phase_mean", "phase1", "phase2", "reward"],
                        help="How to compute correct(d): "
                             "phase_mean = mean(phase1, phase2) ∈ {0, 0.5, 1.0} (default), "
                             "phase1 = phase1_completed only, "
                             "phase2 = phase2_completed only, "
                             "reward = reward field > success_threshold")
    parser.add_argument("--success_threshold", type=float, default=0.5,
                        help="Threshold when --success_mode=reward (reward > threshold → correct)")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    # ── 1. Load artifacts ────────────────────────────────────────────────
    print("Loading TopicK artifacts …")
    topic_emb = load_pkl(args.artifact_dir, "topic_emb.pkl")
    query_emb = load_pkl(args.artifact_dir, "query_emb.pkl")
    topic_list = load_pkl(args.artifact_dir, "topic_list.pkl")
    T = len(topic_list)
    N = query_emb.shape[0]
    print(f"  {T} topics, {N} training examples")

    topic_emb_t = torch.FloatTensor(topic_emb).to(device)
    model = _TopicPredictor(topic_emb_t).to(device)
    ckpt = os.path.join(args.artifact_dir, "topic_predictor.pt")
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()

    # ── 2. Compute t_hat(d, t) for all training examples ────────────────
    print("Computing predicted topic distributions t_hat(d, t) …")
    query_emb_t = torch.FloatTensor(query_emb).to(device)
    with torch.no_grad():
        logits = model(query_emb_t)
        t_hat = torch.sigmoid(logits).cpu().numpy()  # [N, T]
    print(f"  t_hat shape: {t_hat.shape}")

    # ── 3. Load training data to build instance_id → index mapping ───────
    print("Loading training data for index alignment …")
    records = []
    with open(args.data_path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    assert len(records) == N, (
        f"Training data has {len(records)} records but artifacts have {N} examples"
    )

    id_to_idx = {}
    for i, rec in enumerate(records):
        instance_id = rec.get("instance_id", str(i))
        id_to_idx[instance_id] = i
        id_to_idx[str(i)] = i
        id_to_idx[i] = i

    # ── 4. Load zero-shot results and determine correct(d) ──────────────
    print(f"Loading zero-shot results from {args.results_jsonl} …")
    print(f"  Success mode: {args.success_mode}")
    correct = np.zeros(N, dtype=np.float32)
    matched = 0

    with open(args.results_jsonl, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            result = json.loads(line)

            idx = result.get("idx")
            iid = result.get("instance_id")
            data_idx = None
            if idx is not None and idx in id_to_idx:
                data_idx = id_to_idx[idx]
            elif iid is not None and iid in id_to_idx:
                data_idx = id_to_idx[iid]
            elif idx is not None:
                data_idx = int(idx)

            if data_idx is None or data_idx >= N:
                continue

            sm = args.success_mode
            if sm == "phase_mean":
                p1 = float(bool(result.get("phase1_completed", False)))
                p2 = float(bool(result.get("phase2_completed", False)))
                correct[data_idx] = (p1 + p2) / 2.0
            elif sm == "phase1":
                correct[data_idx] = 1.0 if result.get("phase1_completed", False) else 0.0
            elif sm == "phase2":
                correct[data_idx] = 1.0 if result.get("phase2_completed", False) else 0.0
            elif sm == "reward":
                correct[data_idx] = 1.0 if float(result.get("reward", 0)) > args.success_threshold else 0.0
            matched += 1

    print(f"  Matched {matched}/{N} examples")
    print(f"  Mean correct(d): {correct.mean():.4f}")
    dist_vals, dist_counts = np.unique(correct, return_counts=True)
    for v, c in zip(dist_vals, dist_counts):
        print(f"    correct={v:.1f}: {c} examples ({c/N:.1%})")

    # ── 5. Compute model-specific topical knowledge (Eq. 5) ──────────────
    print("Computing model-specific topical knowledge p_M(t) …")
    numerator = (t_hat * correct[:, None]).sum(axis=0)   # [T]
    denominator = t_hat.sum(axis=0)                       # [T]
    topic_knowledge = numerator / (denominator + 1e-10)   # [T]

    print(f"  topic_knowledge shape: {topic_knowledge.shape}")
    print(f"  Range: [{topic_knowledge.min():.4f}, {topic_knowledge.max():.4f}]")
    print(f"  Mean:  {topic_knowledge.mean():.4f}")
    print()
    print("  Per-topic model accuracy:")
    for i, t in enumerate(topic_list):
        print(f"    [{i:3d}] {t:40s}  p_M={topic_knowledge[i]:.4f}")

    # ── 6. Backup old and save new ───────────────────────────────────────
    old_path = os.path.join(args.artifact_dir, "topic_knowledge.pkl")
    backup_path = os.path.join(args.artifact_dir, "topic_knowledge_freq.pkl")
    if os.path.exists(old_path) and not os.path.exists(backup_path):
        shutil.copy2(old_path, backup_path)
        print(f"  Backed up old topic_knowledge → {backup_path}")

    save_pkl(topic_knowledge, args.artifact_dir, "topic_knowledge.pkl")
    print("\nDone!  topic_knowledge.pkl now contains model-specific values.")


if __name__ == "__main__":
    main()
