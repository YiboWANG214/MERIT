"""
Paper-faithful preprocessing for TopicK memory retrieval (EMNLP 2025).

Implements the full pipeline described in the paper:
  Stage 1  – Topic Mining via BERTopic on query+SQL corpus
  Stage 2  – Core Topic Matching per example via BM25+cosine candidates → GPT-4o
  Stage 3  – Distinctiveness-aware soft labels (DST)
  Stage 4  – MLP topic predictor training with soft labels
  Stage 5  – Artifact export

Usage (full pipeline):
    python preprocess_topick.py \
        --data_path data/bird-interact-lite/bird_interact_data.jsonl \
        --output_dir topick_artifacts \
        --epochs 80 --lr 1e-4

Artifacts produced (saved to --output_dir):
    topic_list.pkl          – list of T topic name strings
    topic_emb.pkl           – numpy array  [T, 768]
    query_emb.pkl           – numpy array  [N, 768]
    query_labels.pkl        – numpy array  [N, T]  (DST soft labels)
    topic_predictor.pt      – trained MLP state dict
    query_clf_logit.pkl     – torch tensor [N, T]
    topic_knowledge.pkl     – numpy array  [T]  (frequency prior; replace
                              with model-specific version via
                              compute_topical_knowledge.py after a zero-shot run)
    core_topics.pkl         – list[list[str]]  per-example core topics
    bertopic_model/         – saved BERTopic model (for inspection)
"""

import argparse
import json
import math
import os
import pickle
import re
import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.utils.data as data
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


# ── Stage 1: Topic Mining via BERTopic ────────────────────────────────────────

def build_corpus_texts(records):
    """Build a list of text documents for BERTopic: combine query + SQL."""
    texts = []
    for rec in records:
        query = rec.get("amb_user_query", rec.get("query", ""))
        sql_parts = rec.get("sol_sql", [])
        sql_text = " ".join(sql_parts) if isinstance(sql_parts, list) else str(sql_parts)
        sql_clean = re.sub(r"--[^\n]*", "", sql_text)
        sql_clean = re.sub(r"/\*.*?\*/", "", sql_clean, flags=re.DOTALL)
        texts.append(f"{query} {sql_clean}")
    return texts


def mine_topics_bertopic(corpus_texts, sbert_model, min_topic_size=5, nr_topics="auto"):
    """Run BERTopic to discover topics from the corpus.

    Returns:
        topic_labels: list[str] – human-readable topic name per cluster
        doc_topics:   list[int] – topic id assigned to each document (-1 = outlier)
        topic_model:  BERTopic instance
    """
    from bertopic import BERTopic
    from sklearn.feature_extraction.text import CountVectorizer
    from bertopic.representation import KeyBERTInspired

    vectorizer = CountVectorizer(stop_words="english", ngram_range=(1, 3))
    representation_model = KeyBERTInspired(top_n_words=5)

    topic_model = BERTopic(
        embedding_model=sbert_model,
        vectorizer_model=vectorizer,
        representation_model=representation_model,
        min_topic_size=min_topic_size,
        nr_topics=nr_topics,
        verbose=True,
    )

    doc_topics, _probs = topic_model.fit_transform(corpus_texts)

    topic_info = topic_model.get_topic_info()
    topic_labels = []
    for _, row in topic_info.iterrows():
        tid = row["Topic"]
        if tid == -1:
            continue
        words = topic_model.get_topic(tid)
        label = " ".join([w for w, _ in words[:3]])
        topic_labels.append(label)

    return topic_labels, doc_topics, topic_model


# ── Stage 2: Core Topic Matching via BM25 + cosine + GPT-4o ──────────────────

def _bm25_score_topics(doc_text, topic_labels, k1=1.5, b=0.75):
    """Score each topic against a document using BM25. Returns np array [T]."""
    from collections import Counter as Ctr

    def tokenize(t):
        return re.findall(r"\b\w+\b", t.lower())

    doc_toks = tokenize(doc_text)
    if not doc_toks:
        return np.zeros(len(topic_labels), dtype=np.float32)

    doc_tf = Ctr(doc_toks)
    dl = len(doc_toks)

    topic_toks_list = [tokenize(t) for t in topic_labels]
    N = len(topic_labels)
    avgdl = np.mean([len(t) for t in topic_toks_list]) if topic_toks_list else 1.0

    df = Counter()
    for toks in topic_toks_list:
        for tok in set(toks):
            df[tok] += 1

    scores = np.zeros(N, dtype=np.float32)
    for i, t_toks in enumerate(topic_toks_list):
        s = 0.0
        for tok in t_toks:
            if tok not in doc_tf:
                continue
            tf = doc_tf[tok]
            dft = df.get(tok, 0)
            idf_val = math.log((N - dft + 0.5) / (dft + 0.5) + 1.0)
            s += idf_val * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / max(avgdl, 1)))
        scores[i] = s
    return scores


def _cosine_score_topics(doc_emb, topic_embs):
    """Cosine similarity between a single doc embedding and all topic embeddings."""
    doc_norm = doc_emb / (np.linalg.norm(doc_emb) + 1e-10)
    topic_norms = topic_embs / (np.linalg.norm(topic_embs, axis=1, keepdims=True) + 1e-10)
    return (topic_norms @ doc_norm).astype(np.float32)


def select_candidate_topics(doc_text, doc_emb, topic_labels, topic_embs, top_bm25=10, top_cos=10):
    """BM25 top-k + cosine top-k (excluding BM25 picks) → merged candidate set."""
    bm25 = _bm25_score_topics(doc_text, topic_labels)
    cos = _cosine_score_topics(doc_emb, topic_embs)

    bm25_topk = set(np.argsort(bm25)[-top_bm25:].tolist())
    remaining_cos = cos.copy()
    for idx in bm25_topk:
        remaining_cos[idx] = -999
    cos_topk = set(np.argsort(remaining_cos)[-top_cos:].tolist())

    return sorted(bm25_topk | cos_topk)


def gpt4o_select_core_topics(
    query_text, sql_text, candidate_topic_names, client, model="gpt-4o-akozubek",
    max_retries=3
):
    """Call GPT-4o to pick core topics from the candidate set.

    Uses the exact prompt from the TopicK paper (Appendix A), adapted for our
    SQL domain by showing the query and SQL solution as the demonstration.
    """
    demonstration = f"Query: {query_text}\nSQL Solution: {sql_text}"
    candidate_str = ", ".join(candidate_topic_names)

    # Paper-faithful prompt (Appendix A of TopicK EMNLP 2025)
    prompt = (
        "You will receive a question-answer demonstration along with a candidate "
        "topic set. Your task is to output relevant topics of the demonstration. "
        "You may choose topics from the candidate topic set, or you can create "
        "new relevant topics. You must provide at least five topics. "
        "Do not include any explanation or numbers. "
        "Please just output the list of relevant topics, separated by commas.\n\n"
        f"Demonstration: {demonstration}\n\n"
        f"Candidate topic set: {candidate_str}"
    )

    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=512,
            )
            raw = resp.choices[0].message.content.strip()
            topics = [t.strip() for t in raw.split(",") if t.strip()]
            return topics
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                print(f"  GPT-4o failed after {max_retries} retries: {e}")
    return []


def assign_core_topics_batch(
    records, query_embs, topic_labels, topic_embs, client,
    gpt4o_model="gpt-4o-akozubek", top_bm25=10, top_cos=10,
    cache_path=None,
):
    """For each training example, select candidate topics then call GPT-4o.

    Returns: list[list[str]] – core topic names per example.
    """
    if cache_path and os.path.exists(cache_path):
        print(f"  Loading cached core topics from {cache_path}")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    core_topics_per_example = []
    for i, rec in enumerate(tqdm(records, desc="Core topic matching (GPT-4o)")):
        query = rec.get("amb_user_query", rec.get("query", ""))
        sql_parts = rec.get("sol_sql", [])
        sql_text = " ".join(sql_parts) if isinstance(sql_parts, list) else str(sql_parts)
        doc_text = f"{query} {sql_text}"

        cand_idxs = select_candidate_topics(
            doc_text, query_embs[i], topic_labels, topic_embs,
            top_bm25=top_bm25, top_cos=top_cos,
        )
        cand_names = [topic_labels[j] for j in cand_idxs]

        selected = gpt4o_select_core_topics(
            query, sql_text, cand_names, client, model=gpt4o_model,
        )
        core_topics_per_example.append(selected)

        if (i + 1) % 100 == 0:
            print(f"  [{i+1}/{len(records)}] last example got {len(selected)} core topics")

    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(core_topics_per_example, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  Cached core topics → {cache_path}")

    return core_topics_per_example


# ── Stage 3: Distinctiveness-aware Soft Labels (DST) ──────────────────────────

def compute_dst_soft_labels(
    core_topics_per_example, query_embs, topic_labels, topic2idx,
    knn_k=100,
):
    """Compute paper Eq. 2-3 soft labels using BM25-based DST.

    For each example d and core topic t:
        DST(d, t) = exp(BM25(d, t)) / (1 + sum_over_neighbors(exp(BM25(d', t))))
        soft_label[d, t] = DST(d, t) / max_t'(DST(d, t'))

    Returns: np.ndarray [N, T] soft labels.
    """
    N = len(core_topics_per_example)
    T = len(topic_labels)
    labels = np.zeros((N, T), dtype=np.float32)

    from sklearn.neighbors import NearestNeighbors
    nn_model = NearestNeighbors(n_neighbors=min(knn_k + 1, N), metric="cosine")
    nn_model.fit(query_embs)
    _, neighbor_indices = nn_model.kneighbors(query_embs)

    print("Computing DST soft labels …")
    for i in tqdm(range(N)):
        core = core_topics_per_example[i]
        if not core:
            continue

        core_idxs = [topic2idx[t] for t in core if t in topic2idx]
        if not core_idxs:
            continue

        neighbors = neighbor_indices[i, 1:]

        dst_vals = {}
        for tidx in core_idxs:
            topic_name = topic_labels[tidx]
            bm25_d = _bm25_score_topics_single(i, tidx, topic_name)
            numerator = math.exp(min(bm25_d, 20))

            denom = 1.0
            for ni in neighbors:
                bm25_n = _bm25_score_topics_single_cache.get((ni, tidx), 0.0)
                denom += math.exp(min(bm25_n, 20))

            dst_vals[tidx] = numerator / denom

        if not dst_vals:
            continue

        max_dst = max(dst_vals.values())
        if max_dst < 1e-12:
            continue
        for tidx, val in dst_vals.items():
            labels[i, tidx] = val / max_dst

    return labels


_bm25_score_topics_single_cache = {}


def _bm25_score_topics_single(doc_idx, topic_idx, topic_name):
    """Look up or compute a BM25 score for one (doc, topic) pair."""
    key = (doc_idx, topic_idx)
    if key in _bm25_score_topics_single_cache:
        return _bm25_score_topics_single_cache[key]
    return 0.0


def precompute_bm25_cache(records, topic_labels):
    """Pre-compute BM25 scores for all (document, topic) pairs and cache them."""
    global _bm25_score_topics_single_cache
    _bm25_score_topics_single_cache = {}

    print("Pre-computing BM25 cache for DST …")
    for i, rec in enumerate(tqdm(records)):
        query = rec.get("amb_user_query", rec.get("query", ""))
        sql_parts = rec.get("sol_sql", [])
        sql_text = " ".join(sql_parts) if isinstance(sql_parts, list) else str(sql_parts)
        doc_text = f"{query} {sql_text}"

        scores = _bm25_score_topics(doc_text, topic_labels)
        for j, s in enumerate(scores):
            if abs(s) > 1e-8:
                _bm25_score_topics_single_cache[(i, j)] = float(s)


# ── Topic predictor MLP (same architecture as TopicK reference) ───────────────

class TopicPredictor(nn.Module):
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


class EmbLabelDataset(data.Dataset):
    def __init__(self, X, Y):
        self.X = X
        self.Y = Y

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Paper-faithful TopicK preprocessing")
    parser.add_argument("--data_path", type=str, required=True,
                        help="Path to bird_interact_data.jsonl")
    parser.add_argument("--output_dir", type=str, default="topick_artifacts",
                        help="Directory to save artifacts")
    parser.add_argument("--sbert_model", type=str,
                        default="sentence-transformers/all-mpnet-base-v2")

    # BERTopic options
    parser.add_argument("--min_topic_size", type=int, default=5,
                        help="BERTopic min_topic_size")
    parser.add_argument("--nr_topics", type=str, default="auto",
                        help="BERTopic nr_topics (int or 'auto')")

    # GPT-4o for core topic matching
    parser.add_argument("--gpt4o_model", type=str, default="gpt-4o-akozubek",
                        help="GPT-4o deployment name for core topic matching")
    parser.add_argument("--skip_gpt4o", action="store_true",
                        help="Skip GPT-4o step and assign topics by BM25+cosine overlap only")

    # DST options
    parser.add_argument("--dst_knn_k", type=int, default=100,
                        help="Number of nearest neighbors for DST computation")

    # MLP training
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="Learning rate (paper uses 1e-4 to 1e-5)")
    parser.add_argument("--device", type=str, default=None)

    args = parser.parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    nr_topics = args.nr_topics
    if nr_topics != "auto":
        nr_topics = int(nr_topics)

    # ── 1. Load data ─────────────────────────────────────────────────────
    print("Loading data …")
    records = []
    with open(args.data_path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    N = len(records)
    print(f"  {N} records loaded")

    # ── 2. Embed queries with SentenceBERT ───────────────────────────────
    print(f"Loading SentenceBERT: {args.sbert_model}")
    sbert = SentenceTransformer(args.sbert_model)
    sbert = sbert.to(device)
    sbert.eval()

    all_query_texts = [
        rec.get("amb_user_query", rec.get("query", "")) for rec in records
    ]

    print("Embedding queries …")
    query_emb = sbert.encode(all_query_texts, show_progress_bar=True, batch_size=512)
    query_emb = np.array(query_emb)
    print(f"  query_emb shape: {query_emb.shape}")

    # ── 3. Stage 1: Topic Mining via BERTopic ────────────────────────────
    print("\n=== Stage 1: Topic Mining (BERTopic) ===")
    corpus_texts = build_corpus_texts(records)
    topic_labels, doc_topics, topic_model = mine_topics_bertopic(
        corpus_texts, sbert, min_topic_size=args.min_topic_size, nr_topics=nr_topics,
    )
    T = len(topic_labels)
    print(f"  {T} topics mined")
    for i, label in enumerate(topic_labels[:20]):
        print(f"    [{i}] {label}")
    if T > 20:
        print(f"    … and {T - 20} more")

    bertopic_dir = os.path.join(args.output_dir, "bertopic_model")
    topic_model.save(bertopic_dir)
    print(f"  BERTopic model saved → {bertopic_dir}")

    topic2idx = {t: i for i, t in enumerate(topic_labels)}

    print("Embedding topics …")
    with torch.no_grad():
        topic_emb = sbert.encode(topic_labels, show_progress_bar=False)
    topic_emb = np.array(topic_emb)
    print(f"  topic_emb shape: {topic_emb.shape}")

    # ── 4. Stage 2: Core Topic Matching ──────────────────────────────────
    print("\n=== Stage 2: Core Topic Matching ===")
    core_topics_cache = os.path.join(args.output_dir, "core_topics.pkl")

    if args.skip_gpt4o:
        print("  --skip_gpt4o: using BM25+cosine overlap as core topics")
        core_topics_per_example = []
        for i, rec in enumerate(tqdm(records, desc="BM25+cosine topic assignment")):
            query = rec.get("amb_user_query", rec.get("query", ""))
            sql_parts = rec.get("sol_sql", [])
            sql_text = " ".join(sql_parts) if isinstance(sql_parts, list) else str(sql_parts)
            doc_text = f"{query} {sql_text}"
            cand_idxs = select_candidate_topics(
                doc_text, query_emb[i], topic_labels, topic_emb,
            )
            core_topics_per_example.append([topic_labels[j] for j in cand_idxs])

        with open(core_topics_cache, "wb") as f:
            pickle.dump(core_topics_per_example, f, protocol=pickle.HIGHEST_PROTOCOL)
    else:
        from openai import AzureOpenAI
        from src.llm_utils.config_azure import model_config

        api_key = (model_config.get("azure_openai", {}).get("api_key") or
                   os.getenv("AZURE_OPENAI_API_KEY") or os.getenv("AZURE_OPENAI_KEY"))
        endpoint = (model_config.get("azure_openai", {}).get("endpoint") or
                    os.getenv("AZURE_OPENAI_ENDPOINT") or os.getenv("AZURE_OPENAI_BASE"))
        api_version = (model_config.get("azure_openai", {}).get("api_version") or
                       os.getenv("AZURE_OPENAI_API_VERSION") or "2024-02-15-preview")

        client = AzureOpenAI(azure_endpoint=endpoint, api_key=api_key, api_version=api_version)

        core_topics_per_example = assign_core_topics_batch(
            records, query_emb, topic_labels, topic_emb, client,
            gpt4o_model=args.gpt4o_model,
            cache_path=core_topics_cache,
        )

    topic_usage = Counter()
    for ct in core_topics_per_example:
        topic_usage.update(ct)
    active_topics = [t for t, c in topic_usage.items() if c >= 2]
    print(f"  {len(active_topics)} topics used by ≥2 examples (out of {T})")

    # Prune topics that are never assigned
    if len(active_topics) < T:
        print(f"  Pruning {T - len(active_topics)} unused topics")
        old2new = {}
        new_topic_labels = []
        for t in active_topics:
            old2new[t] = len(new_topic_labels)
            new_topic_labels.append(t)
        topic_labels = new_topic_labels
        topic2idx = {t: i for i, t in enumerate(topic_labels)}
        T = len(topic_labels)
        topic_emb = sbert.encode(topic_labels, show_progress_bar=False)
        topic_emb = np.array(topic_emb)
        core_topics_per_example = [
            [t for t in ct if t in topic2idx] for ct in core_topics_per_example
        ]
        print(f"  After pruning: {T} topics, topic_emb shape: {topic_emb.shape}")

    # ── 5. Stage 3: DST Soft Labels ─────────────────────────────────────
    print("\n=== Stage 3: Distinctiveness-aware Soft Labels (DST) ===")
    precompute_bm25_cache(records, topic_labels)
    labels = compute_dst_soft_labels(
        core_topics_per_example, query_emb, topic_labels, topic2idx,
        knn_k=args.dst_knn_k,
    )
    nonzero_labels = (labels > 0).sum()
    print(f"  Soft label matrix: {labels.shape}, {nonzero_labels} non-zero entries")
    print(f"  Mean non-zero label value: {labels[labels > 0].mean():.4f}")

    # ── 6. Frequency-based topic priors (initial; override later) ────────
    topic_mask = (labels > 0).astype(np.float32)
    topic_knowledge = topic_mask.mean(axis=0)  # [T]
    print(f"  Topic priors (frequency): "
          f"min={topic_knowledge.min():.4f}, max={topic_knowledge.max():.4f}, "
          f"mean={topic_knowledge.mean():.4f}")

    # ── 7. Stage 4: Train MLP topic predictor ────────────────────────────
    print(f"\n=== Stage 4: MLP Training ({args.epochs} epochs, lr={args.lr}) ===")
    topic_emb_tensor = torch.FloatTensor(topic_emb).to(device)
    model = TopicPredictor(topic_emb_tensor).to(device)
    optimizer = torch.optim.Adam(model.mlp.parameters(), lr=args.lr)
    criterion = nn.BCEWithLogitsLoss()

    train_X = torch.FloatTensor(query_emb)
    train_Y = torch.FloatTensor(labels)
    dataset = EmbLabelDataset(train_X, train_Y)
    train_loader = data.DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            logits = model(bx)
            loss = criterion(logits, by)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * bx.size(0)
        avg_loss = total_loss / N
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}/{args.epochs} — loss {avg_loss:.6f}")

    # ── 8. Pre-compute query_clf_logit ───────────────────────────────────
    print("Pre-computing query_clf_logit …")
    model.eval()
    all_logits = []
    inf_loader = data.DataLoader(
        EmbLabelDataset(train_X, train_Y), batch_size=1024, shuffle=False
    )
    with torch.no_grad():
        for bx, _ in inf_loader:
            bx = bx.to(device)
            logits = model(bx)
            all_logits.append(logits.cpu())
    query_clf_logit = torch.cat(all_logits, dim=0)
    print(f"  query_clf_logit shape: {query_clf_logit.shape}")

    # ── 9. Stage 5: Save all artifacts ───────────────────────────────────
    print("\n=== Stage 5: Saving artifacts ===")

    def _save(obj, name):
        path = os.path.join(args.output_dir, name)
        with open(path, "wb") as fw:
            pickle.dump(obj, fw, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"  Saved {path}")

    _save(topic_labels, "topic_list.pkl")
    _save(topic_emb, "topic_emb.pkl")
    _save(query_emb, "query_emb.pkl")
    _save(labels, "query_labels.pkl")
    _save(topic_knowledge, "topic_knowledge.pkl")
    _save(query_clf_logit, "query_clf_logit.pkl")
    _save(core_topics_per_example, "core_topics.pkl")

    torch.save(model.state_dict(), os.path.join(args.output_dir, "topic_predictor.pt"))
    print(f"  Saved {os.path.join(args.output_dir, 'topic_predictor.pt')}")

    print(f"\nDone!  {T} topics, {N} examples.")
    print(f"Artifacts saved to: {args.output_dir}")
    print("\nNext step: run a zero-shot evaluation, then use compute_topical_knowledge.py "
          "to replace topic_knowledge.pkl with model-specific values.")


if __name__ == "__main__":
    main()
