# episode_memory.py

import json
import math
import numpy as np
from typing import List, Dict, Optional, Tuple
from datetime import datetime
import os
from openai import AzureOpenAI

import re
import pickle
import torch
import torch.nn as nn
from src.llm_utils.config_azure import model_config


# ── TopicK helpers (matching the TopicK EMNLP 2025 reference) ────────────────

def _topick_filtering(score_mat: torch.Tensor, quantile: float = 0.1) -> torch.Tensor:
    th = torch.quantile(score_mat, quantile, dim=-1, keepdim=True)
    return torch.where(score_mat <= th, torch.tensor(0.0, device=score_mat.device), score_mat)


def _topick_rank_normalize(score_mat: torch.Tensor, weight: float = 0.1) -> torch.Tensor:
    sorted_idx = torch.argsort(score_mat, dim=-1, descending=True)
    rank_mat = torch.zeros_like(score_mat, dtype=torch.long)
    rank_mat.scatter_(-1, sorted_idx,
                      torch.arange(score_mat.size(-1), device=score_mat.device).expand_as(sorted_idx))
    return (1.0 / (rank_mat + 1).float()) ** weight


class _TopicPredictor(nn.Module):
    """Same architecture as TopicK reference: 3-layer MLP + dot product with topic_emb."""
    def __init__(self, topic_emb_tensor: torch.Tensor):
        super().__init__()
        self.topic_emb = nn.Parameter(topic_emb_tensor, requires_grad=False)
        dim = topic_emb_tensor.shape[1]
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim), nn.ReLU(),
            nn.Linear(dim, dim), nn.ReLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.mm(self.mlp(x), self.topic_emb.T)


def _tokenize(text: str) -> List[str]:
    """Simple tokenizer: lowercase alphanumeric tokens."""
    if not text:
        return []
    return re.findall(r"\b\w+\b", text.lower())


class _MementoRetrieverClassifier(nn.Module):
    """Memento-style bi-encoder retriever: shared SentenceBERT + MLP classifier.
    Architecture matches Memento's MemoryRetrieverClassifier so checkpoints are compatible."""
    def __init__(self, sentence_bert, hidden_size: int):
        super().__init__()
        self.sentence_bert = sentence_bert
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 2),
        )

    def forward(self, ids1, mask1, ids2, mask2):
        o1 = self.sentence_bert(ids1, attention_mask=mask1).last_hidden_state[:, 0]
        o2 = self.sentence_bert(ids2, attention_mask=mask2).last_hidden_state[:, 0]
        return self.classifier(torch.cat([o1, o2], dim=1))


class EpisodeMemory:
    """Represents a single episode's memory entry."""
    
    def __init__(
        self,
        idx: int,
        query: str,
        interaction_history: List[Dict],
        reward: Optional[float],
        phase1_completed: Optional[bool],
        phase2_completed: Optional[bool],
        success_strategies: List[str],
        failure_reasons: List[str],
        key_insights: str,
        timestamp: str = None,
        is_positive: bool = False,
        info_gaps_resolved: Optional[List[Dict]] = None
    ):
        self.idx = idx
        self.query = query
        self.interaction_history = interaction_history
        self.reward = reward                       # can be None for cold-start
        self.phase1_completed = phase1_completed   # can be None for cold-start
        self.phase2_completed = phase2_completed   # can be None for cold-start
        self.success_strategies = success_strategies
        self.failure_reasons = failure_reasons
        self.key_insights = key_insights
        self.timestamp = timestamp or datetime.now().isoformat()
        self.query_embedding = None  # For retrieval - query only
        self.is_positive = is_positive
        self.info_gaps_resolved = info_gaps_resolved or []
        # MemRL Q-value metadata (per-memory usefulness score)
        self.q_value: float = 0.0
        self.q_visits: int = 0
        self.reward_ma: float = 0.0
    
    def to_dict(self):
        """Convert to dictionary for storage."""
        d = {
            "idx": self.idx,
            "query": self.query,
            "interaction_history": self.interaction_history,
            "reward": self.reward,
            "phase1_completed": self.phase1_completed,
            "phase2_completed": self.phase2_completed,
            "success_strategies": self.success_strategies,
            "failure_reasons": self.failure_reasons,
            "key_insights": self.key_insights,
            "timestamp": self.timestamp,
            "query_embedding": self.query_embedding.tolist() if self.query_embedding is not None else None,
            "is_positive": self.is_positive,
            "info_gaps_resolved": self.info_gaps_resolved,
        }
        if self.q_visits > 0:
            d["q_value"] = self.q_value
            d["q_visits"] = self.q_visits
            d["reward_ma"] = self.reward_ma
        return d
    
    @classmethod
    def from_dict(cls, data: Dict):
        """Create from dictionary."""
        memory = cls(
            idx=data["idx"],
            query=data["query"],
            interaction_history=data["interaction_history"],
            reward=data.get("reward", None),
            phase1_completed=data.get("phase1_completed", None),
            phase2_completed=data.get("phase2_completed", None),
            success_strategies=data.get("success_strategies", []),
            failure_reasons=data.get("failure_reasons", []),
            key_insights=data.get("key_insights", ""),
            timestamp=data.get("timestamp"),
            is_positive=data.get("is_positive", False),
            info_gaps_resolved=data.get("info_gaps_resolved", []),
        )
        # Load query embedding if it exists
        if data.get("query_embedding"):
            memory.query_embedding = np.array(data["query_embedding"])
        # Backward compatibility: if old 'embedding' field exists, use it as query_embedding
        elif data.get("embedding"):
            memory.query_embedding = np.array(data["embedding"])
        # MemRL Q-value metadata
        memory.q_value = float(data.get("q_value", 0.0))
        memory.q_visits = int(data.get("q_visits", 0))
        memory.reward_ma = float(data.get("reward_ma", 0.0))
        return memory
    
    def get_query_for_embedding(self):
        """Text for retrieval embedding - query only."""
        return f"Query: {self.query}"


class LongTermMemorySystem:
    """
    Long-term memory system for the SQL agent using Azure OpenAI embeddings.
    Stores episode experiences and retrieves relevant memories based on semantic similarity.
    """
    
    def __init__(
        self,
        memory_file: str,
        embedding_model: str = "zeev-embeddings",
        azure_endpoint: str = None,
        api_key: str = None,
        api_version: str = "",
        max_memories: int = 1000,
        top_k: int = 5,
        retrieval_method: str = "cosine",
        topick_artifact_dir: str = None,
        topick_sbert_model: str = "sentence-transformers/all-mpnet-base-v2",
        topick_candidate_num: int = 100,
        topick_weight_ens: float = 0.53,
        topick_weight_rel: float = 0.1,
        memoryr1_model_path: str = None,
        memoryr1_base_model: str = "Qwen/Qwen3-4B-Instruct-2507",
        memoryr1_candidate_num: int = 10,
        memoryr1_inference_fn=None,
        memento_model_path: str = None,
        memento_pool_path: str = None,
        memento_encoder_name: str = "princeton-nlp/sup-simcse-roberta-base",
        memento_candidate_num: int = 10,
        memrl_alpha: float = 0.1,
        memrl_gamma: float = 0.0,
        memrl_epsilon: float = 0.1,
        memrl_success_reward: float = 1.0,
        memrl_failure_reward: float = -1.0,
        memrl_weight_sim: float = 0.5,
        memrl_weight_q: float = 0.5,
        memrl_candidate_num: int = 50,
        memrl_sim_norm_mean: float = 0.0,
        memrl_sim_norm_std: float = 0.0,
        memrl_q_floor: float = None,
        memrl_recency_boost: float = 0.0,
        memrl_phase: str = "train",
    ):
        """
        Initialize the memory system.

        Args:
            memory_file: Path to file for persisting memories
            embedding_model: Azure OpenAI embedding model name
            azure_endpoint: Azure OpenAI endpoint URL
            api_key: Azure OpenAI API key
            api_version: API version
            max_memories: Maximum number of memories to keep
            top_k: Number of top memories to retrieve
            retrieval_method: "cosine", "bm25", "topicK", "memoryr1", "memento", or "memrl"
            topick_artifact_dir: Directory containing TopicK artifacts (required when retrieval_method="topicK")
            topick_sbert_model: SentenceBERT model name for TopicK embeddings
            topick_candidate_num: Number of cosine candidates before greedy topic selection
            topick_weight_ens: Rank normalization weight (TopicK hyperparameter)
            topick_weight_rel: Relevance vs topic trade-off (TopicK hyperparameter)
            memoryr1_model_path: Path to trained LoRA checkpoint for Memory-R1 selector
            memoryr1_base_model: Base model name for Memory-R1 selector
            memoryr1_candidate_num: Number of cosine candidates before learned selection
            memento_model_path: Path to trained Memento retriever checkpoint (.pt)
            memento_pool_path: Path to Memento memory_pool.jsonl (optional, auto-built from memories if absent)
            memento_encoder_name: SimCSE/SentenceBERT model name for Memento encoder
            memento_candidate_num: Number of Azure-embedding cosine candidates before Memento scoring
            memrl_alpha: Q-learning step size (default 0.1)
            memrl_gamma: Discount factor (default 0.0, single-step)
            memrl_epsilon: Epsilon-greedy exploration rate (default 0.1)
            memrl_success_reward: Reward for task success (default 1.0)
            memrl_failure_reward: Reward for task failure (default -1.0)
            memrl_weight_sim: Weight for similarity in hybrid score (default 0.5)
            memrl_weight_q: Weight for Q-value in hybrid score (default 0.5)
            memrl_candidate_num: Cosine candidates before Q re-ranking (default 50)
            memrl_sim_norm_mean: Precomputed corpus mean for similarity z-norm (0 = use per-call stats)
            memrl_sim_norm_std: Precomputed corpus std for similarity z-norm (0 = use per-call stats)
            memrl_q_floor: Optional minimum Q-value (None = disabled)
            memrl_recency_boost: Additive boost to Q for recently-used memories (0 = disabled)
            memrl_phase: "train" (update Q-values + write memories + explore) or "eval" (frozen Q, no exploration)
        """
        self.memory_file = memory_file
        self.embedding_model = embedding_model
        self.max_memories = max_memories
        self.top_k = top_k
        self.retrieval_method = (retrieval_method or "cosine").lower()
        if self.retrieval_method not in ("cosine", "bm25", "topick", "memoryr1", "memento", "memrl"):
            raise ValueError(f"retrieval_method must be 'cosine', 'bm25', 'topicK', 'memoryr1', 'memento', or 'memrl', got {retrieval_method!r}")
        
        # ── MemRL config (Q-learning on memory items) ─────────────────────────
        self._memrl_alpha: float = memrl_alpha
        self._memrl_gamma: float = memrl_gamma
        self._memrl_epsilon: float = memrl_epsilon
        self._memrl_success_reward: float = memrl_success_reward
        self._memrl_failure_reward: float = memrl_failure_reward
        self._memrl_weight_sim: float = memrl_weight_sim
        self._memrl_weight_q: float = memrl_weight_q
        self._memrl_candidate_num: int = memrl_candidate_num
        self._memrl_sim_norm_mean: float = memrl_sim_norm_mean
        self._memrl_sim_norm_std: float = memrl_sim_norm_std if memrl_sim_norm_std > 1e-9 else 1.0
        self._memrl_q_floor: Optional[float] = memrl_q_floor
        self._memrl_recency_boost: float = memrl_recency_boost
        self._memrl_phase: str = memrl_phase if memrl_phase in ("train", "eval") else "train"
        if self._memrl_phase == "eval":
            self._memrl_epsilon = 0.0  # no exploration during evaluation
        self._memrl_last_retrieved_ids: List[int] = []  # track which memories were used

        self.api_key = (api_key or 
                        model_config.get("azure_openai", {}).get("api_key") or 
                        os.getenv("AZURE_OPENAI_API_KEY") or
                        os.getenv("AZURE_OPENAI_KEY"))
        
        self.azure_endpoint = (azure_endpoint or 
                                model_config.get("azure_openai", {}).get("endpoint") or 
                                os.getenv("AZURE_OPENAI_ENDPOINT") or
                                os.getenv("AZURE_OPENAI_BASE"))
        
        self.api_version = (api_version or 
                            model_config.get("azure_openai", {}).get("api_version") or 
                            os.getenv("AZURE_OPENAI_API_VERSION") or 
                            "2024-02-15-preview")

        # Initialize Azure OpenAI client
        self.client = AzureOpenAI(
            azure_endpoint=self.azure_endpoint,
            api_key=self.api_key,
            api_version=self.api_version
        )
        
        # Load existing memories
        self.memories: List[EpisodeMemory] = []
        self.load_memories()

        # ── TopicK-specific initialization ────────────────────────────────
        self._topick_clf = None
        self._topick_sbert = None
        self._topick_topic_knowledge = None
        self._topick_candidate_num = topick_candidate_num
        self._topick_weight_ens = topick_weight_ens
        self._topick_weight_rel = topick_weight_rel
        self._topick_mem_embeddings = None   # [N, 768] tensor, indexed same as self.memories
        self._topick_mem_query_scores = None # [N, T] pre-computed topic scores per memory

        if self.retrieval_method == "topick":
            self._init_topick(topick_artifact_dir, topick_sbert_model)

        # ── Memory-R1 (offline learned selector) initialization ───────────
        self._memoryr1_model = None
        self._memoryr1_tokenizer = None
        self._memoryr1_candidate_num = memoryr1_candidate_num
        self._memoryr1_device = None
        self._memoryr1_inference_fn = memoryr1_inference_fn

        if self.retrieval_method == "memoryr1":
            if self._memoryr1_inference_fn is not None:
                print(f"[MemoryR1] Using external inference function (multi-GPU pool)")
            else:
                self._init_memoryr1(memoryr1_model_path, memoryr1_base_model)

        # ── Memento (parametric SimCSE retriever) initialization ──────────
        self._memento_model = None
        self._memento_tokenizer = None
        self._memento_device = None
        self._memento_candidate_num = memento_candidate_num
        self._memento_pool_path = memento_pool_path

        if self.retrieval_method == "memento":
            self._init_memento(memento_model_path, memento_encoder_name)

    def _get_embedding(self, text: str) -> np.ndarray:
        """Get embedding for text using Azure OpenAI."""
        try:
            response = self.client.embeddings.create(
                input=text,
                model=self.embedding_model
            )
            return np.array(response.data[0].embedding)
        except Exception as e:
            print(f"Error getting embedding: {e}")
            # Return zero vector as fallback
            return np.zeros(1536)  # ada-002 produces 1536-dim embeddings
    
    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors."""
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    # ── TopicK initialisation and retrieval ───────────────────────────────

    def _init_topick(self, artifact_dir: str, sbert_model_name: str):
        """Load TopicK artifacts and SentenceBERT model."""
        if not artifact_dir or not os.path.isdir(artifact_dir):
            raise ValueError(
                f"topicK retrieval requires --topick_artifact_dir pointing to a valid "
                f"directory with preprocess_topick.py artifacts. Got: {artifact_dir!r}"
            )

        def _load_pkl(name):
            path = os.path.join(artifact_dir, name)
            with open(path, "rb") as f:
                return pickle.load(f)

        topic_emb = _load_pkl("topic_emb.pkl")             # [T, 768]
        topic_knowledge = _load_pkl("topic_knowledge.pkl")  # [T]
        query_clf_logit = _load_pkl("query_clf_logit.pkl")  # torch [N_train, T]

        device = "cuda" if torch.cuda.is_available() else "cpu"

        topic_emb_t = torch.FloatTensor(topic_emb).to(device)
        self._topick_clf = _TopicPredictor(topic_emb_t).to(device)
        ckpt_path = os.path.join(artifact_dir, "topic_predictor.pt")
        self._topick_clf.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        self._topick_clf.eval()

        tk = _topick_rank_normalize(
            torch.FloatTensor(np.clip(topic_knowledge, 0.1, 0.9)).unsqueeze(0),
            self._topick_weight_ens,
        ).squeeze(0).to(device)
        self._topick_topic_knowledge = tk

        # Pre-compute topic scores for training data used to train the MLP.
        # At runtime we only use this for memories whose queries appear in
        # the training set.  For memories not in training data we'll compute
        # on-the-fly from their SentenceBERT embeddings.
        self._topick_train_clf_logit = query_clf_logit  # kept on CPU

        from sentence_transformers import SentenceTransformer
        self._topick_sbert = SentenceTransformer(sbert_model_name)
        self._topick_sbert = self._topick_sbert.to(device)
        self._topick_sbert.eval()

        self._topick_device = device
        self._rebuild_topick_memory_index()
        print(f"TopicK initialized: {topic_emb.shape[0]} topics, "
              f"{len(self.memories)} memories indexed, device={device}")

    def _rebuild_topick_memory_index(self):
        """(Re-)embed all current memories with SentenceBERT and pre-compute their topic scores."""
        if self._topick_sbert is None:
            return
        device = self._topick_device
        if not self.memories:
            self._topick_mem_embeddings = torch.empty(0, 768, device=device)
            self._topick_mem_query_scores = torch.empty(0, self._topick_topic_knowledge.shape[0], device=device)
            return

        texts = [f"Query: {m.query}" for m in self.memories]
        with torch.no_grad():
            embs = self._topick_sbert.encode(texts, show_progress_bar=False, convert_to_numpy=True)
        self._topick_mem_embeddings = torch.FloatTensor(embs).to(device)

        with torch.no_grad():
            logits = self._topick_clf(self._topick_mem_embeddings)
            probs = torch.sigmoid(logits)
            filtered = _topick_filtering(probs)
            self._topick_mem_query_scores = _topick_rank_normalize(
                filtered / (self._topick_topic_knowledge.unsqueeze(0) + 1e-2),
                self._topick_weight_ens,
            )

    def _topicK_retrieve(
        self, query: str, candidate_memories: List[EpisodeMemory], k: int
    ) -> List[EpisodeMemory]:
        """
        TopicK greedy selection: pick k memories that jointly maximise
        relevance + topic coverage for the query.

        Follows the algorithm in TopicKRetriever.topicK_search() from the
        TopicK EMNLP 2025 reference code.
        """
        device = self._topick_device

        with torch.no_grad():
            q_emb_np = self._topick_sbert.encode([f"Query: {query}"], show_progress_bar=False)
        q_emb = torch.FloatTensor(q_emb_np).to(device)  # [1, 768]

        with torch.no_grad():
            test_topic_prob = self._topick_clf(q_emb)
            test_topic_prob = _topick_rank_normalize(
                _topick_filtering(test_topic_prob), self._topick_weight_ens
            )  # [1, T]

        # Map candidate memories to indices in self.memories
        mem_id_map = {id(m): i for i, m in enumerate(self.memories)}
        cand_global_idxs = [mem_id_map[id(m)] for m in candidate_memories]

        near_reps = self._topick_mem_embeddings[cand_global_idxs]  # [C, 768]
        near_topic_prob = self._topick_mem_query_scores[cand_global_idxs]  # [C, T]

        rel_scores = torch.matmul(q_emb, near_reps.T).squeeze(0)  # [C]

        selected = []
        actual_k = min(k, len(candidate_memories))

        while len(selected) < actual_k:
            if len(selected) == 0:
                next_topic_prob = near_topic_prob  # [C, T]
            else:
                current_emb = near_reps[selected].mean(dim=0, keepdim=True)  # [1, 768]
                blended = (near_reps + len(selected) * current_emb) / (len(selected) + 1)
                with torch.no_grad():
                    blended_logits = torch.sigmoid(self._topick_clf(blended))
                    next_topic_prob = _topick_rank_normalize(
                        _topick_filtering(blended_logits) / (self._topick_topic_knowledge.unsqueeze(0) + 1e-2),
                        self._topick_weight_ens,
                    )  # [C, T]

            topic_scores = torch.matmul(test_topic_prob, next_topic_prob.T).squeeze(0)  # [C]

            rel_z = (rel_scores - rel_scores.mean()) / (rel_scores.std(unbiased=False) + 1e-8)
            topic_z = (topic_scores - topic_scores.mean()) / (topic_scores.std(unbiased=False) + 1e-8)
            total = rel_z * self._topick_weight_rel + topic_z  # [C]

            for idx in selected:
                total[idx] = -float("inf")
            next_idx = torch.argmax(total).item()
            selected.append(next_idx)

        return [candidate_memories[i] for i in selected]

    # ── Memory-R1 (offline learned selector) ─────────────────────────────

    def _init_memoryr1(self, model_path: str, base_model: str):
        """Load the offline-trained LoRA selector model for Memory-R1 retrieval."""
        import torch
        from transformers import AutoTokenizer, BitsAndBytesConfig
        from trl import AutoModelForCausalLMWithValueHead
        from peft import PeftModel

        if not model_path or not os.path.isdir(model_path):
            raise ValueError(
                f"memoryr1_model_path must be a directory with a trained LoRA checkpoint, got {model_path!r}"
            )

        self._memoryr1_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[MemoryR1] Loading selector: base={base_model}, lora={model_path}")

        self._memoryr1_tokenizer = AutoTokenizer.from_pretrained(
            base_model, trust_remote_code=True
        )
        if self._memoryr1_tokenizer.pad_token is None:
            self._memoryr1_tokenizer.pad_token = self._memoryr1_tokenizer.eos_token

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLMWithValueHead.from_pretrained(
            base_model,
            quantization_config=bnb_config,
            torch_dtype=torch.bfloat16,
            device_map=None,
            trust_remote_code=True,
        ).to(self._memoryr1_device)
        model.pretrained_model = PeftModel.from_pretrained(
            model.pretrained_model, model_path, is_trainable=False
        )
        model.eval()
        self._memoryr1_model = model
        print(f"[MemoryR1] Selector loaded successfully")

    @staticmethod
    def _format_memory_entry_for_prompt(idx: int, mem: "EpisodeMemory") -> str:
        """Format one memory entry with full content for distillation."""
        query = getattr(mem, "query", "") or ""
        is_positive = getattr(mem, "is_positive", False)
        outcome = "SUCCESS" if is_positive else "FAILURE"
        p1 = "✓" if getattr(mem, "phase1_completed", False) else "✗"
        p2 = "✓" if getattr(mem, "phase2_completed", False) else "✗"
        strategies = getattr(mem, "success_strategies", []) or []
        failures = getattr(mem, "failure_reasons", []) or []
        insights = getattr(mem, "key_insights", "") or ""

        lines = [f"[{idx}] Outcome: {outcome} (Phase1={p1}, Phase2={p2})"]
        lines.append(f"    Query: {query[:300]}")
        if strategies:
            lines.append(f"    Strategies: {'; '.join(strategies[:3])}")
        if failures:
            lines.append(f"    Failures: {'; '.join(failures[:3])}")
        if insights:
            lines.append(f"    Insights: {insights[:200]}")
        return "\n".join(lines)

    def _memoryr1_format_candidates(
        self, query: str, candidates: List["EpisodeMemory"], k: int
    ) -> Tuple[str, Dict[int, "EpisodeMemory"]]:
        """Format candidates into a Memory-R1 style distillation prompt."""
        candidate_map = {}
        candidate_blocks = []
        for i, mem in enumerate(candidates, 1):
            candidate_map[i] = mem
            candidate_blocks.append(
                self._format_memory_entry_for_prompt(i, mem)
            )

        candidates_text = "\n\n".join(candidate_blocks)

        prompt = f"""You are an intelligent memory assistant for Text-to-SQL tasks. You have access to memories from past query-solving episodes.

# CURRENT QUERY
{query}

# CANDIDATE MEMORIES
{candidates_text}

# INSTRUCTIONS
1. Carefully analyze all candidate memories above.
2. Select the {k} most relevant memories for solving the current query.
3. For each selected memory, explain briefly WHY it is relevant:
   - Similar task type (counting, ranking, comparison, aggregation, etc.)?
   - Similar schema or data domain?
   - Similar SQL patterns (joins, subqueries, window functions, etc.)?
   - Useful strategies or lessons from its outcome?
4. Summarize the key takeaways that would help solve the current query.
5. Output your final selection.

# APPROACH (Think step by step):
1. Compare the current query's intent and structure to each candidate
2. Identify which memories offer transferable strategies or warn of pitfalls
3. Prefer successful memories with relevant strategies over failed ones (unless the failure lesson is directly applicable)
4. Among relevant memories, prefer diversity over redundancy
5. First output your reasoning and selected memories, then output the final answer

# OUTPUT FORMAT
First, explain your reasoning and which memories you selected.
Then end with exactly one line:
**Selected:** [comma-separated memory IDs]

Your analysis:"""

        return prompt, candidate_map

    _MEMORYR1_SYSTEM_PROMPT = (
        "You are a memory distillation assistant for Text-to-SQL tasks. "
        "You analyze candidate memories from past episodes, select the most "
        "relevant ones, reason about why they help, and summarize key takeaways. "
        "End your response with a line: **Selected:** [comma-separated IDs]"
    )

    def _memoryr1_retrieve(
        self, query: str, candidate_memories: List["EpisodeMemory"], k: int
    ) -> List["EpisodeMemory"]:
        """
        Memory-R1 style retrieval: the trained selector generates reasoning
        (memory distillation) and then selects the best k memories.
        """
        import re

        prompt, candidate_map = self._memoryr1_format_candidates(query, candidate_memories, k)

        if self._memoryr1_inference_fn is not None:
            response_text = self._memoryr1_inference_fn(prompt)
        else:
            response_text = self._memoryr1_local_generate(prompt)

        # Parse: look for **Selected:** line first, then fall back
        selected_ids = []
        for line in reversed(response_text.strip().split("\n")):
            if "selected" in line.lower() and re.search(r"\d", line):
                numbers = re.findall(r"\b\d+\b", line)
                if numbers:
                    selected_ids = [int(n) for n in numbers[:k]]
                    break
        if not selected_ids:
            numbers = re.findall(r"\b\d+\b", response_text)
            selected_ids = [int(n) for n in numbers[:k]]

        selected = [candidate_map[sid] for sid in selected_ids if sid in candidate_map]

        if not selected:
            selected = candidate_memories[:k]

        return selected

    def _memoryr1_local_generate(self, prompt: str) -> str:
        """Run inference on the locally-loaded memoryr1 model."""
        import torch
        from transformers import GenerationConfig

        messages = [
            {"role": "system", "content": self._MEMORYR1_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        text = self._memoryr1_tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self._memoryr1_tokenizer(text, return_tensors="pt").to(self._memoryr1_device)

        base_model = self._memoryr1_model.pretrained_model
        gen_config = GenerationConfig(
            max_new_tokens=256,
            do_sample=False,
            pad_token_id=self._memoryr1_tokenizer.pad_token_id,
            eos_token_id=self._memoryr1_tokenizer.eos_token_id,
        )

        with torch.no_grad():
            generated = base_model.generate(**inputs, generation_config=gen_config)

        input_length = inputs.input_ids.shape[1]
        output_ids = generated[0][input_length:]
        return self._memoryr1_tokenizer.decode(output_ids, skip_special_tokens=True).strip()

    # ── Memento (parametric SimCSE retriever) ─────────────────────────────

    def _init_memento(self, model_path: str, encoder_name: str):
        """Load the trained Memento MemoryRetrieverClassifier."""
        import torch
        from transformers import AutoTokenizer, AutoModel

        if not model_path or not os.path.exists(model_path):
            raise ValueError(
                f"memento_model_path must point to a .pt checkpoint, got {model_path!r}"
            )

        self._memento_device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[Memento] Loading retriever: encoder={encoder_name}, checkpoint={model_path}")

        self._memento_tokenizer = AutoTokenizer.from_pretrained(encoder_name, use_fast=True)
        backbone = AutoModel.from_pretrained(encoder_name)

        hidden = backbone.config.hidden_size
        self._memento_model = _MementoRetrieverClassifier(backbone, hidden).to(self._memento_device)
        state = torch.load(model_path, map_location=self._memento_device)
        self._memento_model.load_state_dict(state)
        self._memento_model.eval()
        print(f"[Memento] Retriever loaded ({sum(p.numel() for p in self._memento_model.parameters()):,} params)")

    @staticmethod
    def _memento_build_case_text(mem: "EpisodeMemory") -> str:
        """Build compact case representation for the Memento classifier."""
        parts = [mem.query or ""]
        if getattr(mem, "success_strategies", None):
            parts.append("Strategies: " + "; ".join(mem.success_strategies))
        if getattr(mem, "failure_reasons", None):
            parts.append("Failures: " + "; ".join(mem.failure_reasons))
        if getattr(mem, "key_insights", None):
            parts.append("Insights: " + str(mem.key_insights))
        return "\n".join(parts)

    @staticmethod
    def _memento_build_icl_text(case_text: str, plan_text: str = None) -> str:
        """Format as Memento [CASE]/[PLAN] block."""
        parts = ["[CASE]", case_text]
        if plan_text:
            parts.extend(["[PLAN]", plan_text])
        return "\n".join(parts).strip()

    @staticmethod
    def _memento_build_plan_text(mem: "EpisodeMemory") -> str:
        """Condensed interaction trace for the [PLAN] section."""
        history = getattr(mem, "interaction_history", None) or []
        steps = []
        for i, turn in enumerate(history[:10], 1):
            thought = turn.get("thought", "")
            action = turn.get("action", "")
            obj = turn.get("interaction_object", "")
            if thought or action:
                step = f"{i}. [{obj}] {thought[:200]}"
                if action:
                    step += f" -> {action[:100]}"
                steps.append(step)
        return "\n".join(steps)

    def _memento_retrieve(
        self, query: str, candidate_memories: List["EpisodeMemory"], k: int
    ) -> List["EpisodeMemory"]:
        """Score candidates with the Memento parametric retriever and return top-k."""
        import torch

        icl_texts = []
        for mem in candidate_memories:
            case_text = self._memento_build_case_text(mem)
            plan_text = self._memento_build_plan_text(mem)
            icl_texts.append(self._memento_build_icl_text(case_text, plan_text))

        natural_texts = [query] * len(icl_texts)

        with torch.inference_mode():
            t1 = self._memento_tokenizer(
                icl_texts, padding=True, truncation=True, max_length=256, return_tensors="pt"
            )
            t2 = self._memento_tokenizer(
                natural_texts, padding=True, truncation=True, max_length=256, return_tensors="pt"
            )
            ids1 = t1["input_ids"].to(self._memento_device)
            mask1 = t1["attention_mask"].to(self._memento_device)
            ids2 = t2["input_ids"].to(self._memento_device)
            mask2 = t2["attention_mask"].to(self._memento_device)
            logits = self._memento_model(ids1, mask1, ids2, mask2)
            scores = torch.softmax(logits, dim=1)[:, 1].cpu().tolist()

        scored = sorted(zip(scores, candidate_memories), key=lambda x: x[0], reverse=True)
        return [mem for _, mem in scored[:k]]

    # ── MemRL (Q-value hybrid retrieval + online Q-learning) ────────────

    def _memrl_retrieve(
        self, query: str, candidate_memories: List["EpisodeMemory"], k: int
    ) -> List["EpisodeMemory"]:
        """
        MemRL-style retrieval: rank candidates by a hybrid of cosine similarity
        and per-memory Q-value (both z-score normalized), with epsilon-greedy
        exploration.  Matches the scoring logic in MemRL's
        memory_service.retrieve_query including:
        - Precomputed corpus-level sim normalization (when sim_norm_mean/std > 0)
        - Per-call Q normalization with [-3, 3] clamping
        - Optional Q floor and recency boost
        - Epsilon-greedy selection
        """
        import random as _rng

        query_embedding = self._get_embedding(f"Query: {query}")

        scored = []
        for mem in candidate_memories:
            if mem.query_embedding is not None:
                sim = float(self._cosine_similarity(query_embedding, mem.query_embedding))
            else:
                sim = 0.0

            q = mem.q_value

            if self._memrl_recency_boost > 0.0 and hasattr(mem, "timestamp") and mem.timestamp:
                q += self._memrl_recency_boost

            if self._memrl_q_floor is not None:
                q = max(self._memrl_q_floor, q)

            scored.append((sim, q, mem))

        if not scored:
            return []

        # Similarity z-normalization: use precomputed corpus stats when
        # available (sim_norm_mean > 0), otherwise fall back to per-call stats
        # matching MemRL's _normalize_similarity / _normalize_q.
        use_corpus_sim_norm = self._memrl_sim_norm_mean != 0.0 or self._memrl_sim_norm_std != 1.0
        if use_corpus_sim_norm:
            sim_mean = self._memrl_sim_norm_mean
            sim_std = self._memrl_sim_norm_std
        else:
            sims = [s for s, _, _ in scored]
            sim_mean = float(np.mean(sims))
            sim_std = float(np.std(sims))
            if sim_std < 1e-9:
                sim_std = 1.0

        # Q z-normalization: always per-call (same as MemRL)
        qs = [q for _, q, _ in scored]
        q_mean = float(np.mean(qs)) if qs else 0.0
        q_std = float(np.std(qs)) if len(qs) > 1 else 1.0
        if q_std < 1e-9:
            q_std = 1.0

        w_sim = self._memrl_weight_sim
        w_q = self._memrl_weight_q

        enriched = []
        for sim, q, mem in scored:
            sim_z = (sim - sim_mean) / sim_std
            q_z = max(-3.0, min(3.0, (q - q_mean) / q_std))
            hybrid_score = w_sim * sim_z + w_q * q_z
            enriched.append((hybrid_score, sim, q, mem))

        enriched.sort(key=lambda x: x[0], reverse=True)

        actual_k = min(k, len(enriched))
        if _rng.random() < self._memrl_epsilon:
            selected_items = _rng.sample(enriched, actual_k)
        else:
            selected_items = enriched[:actual_k]

        result = [mem for _, _, _, mem in selected_items]

        self._memrl_last_retrieved_ids = [id(mem) for mem in result]

        return result

    def memrl_update_q_values(self, success: bool, retrieved_memories: List["EpisodeMemory"] = None):
        """
        Apply single-step Q-learning update to all memories that were retrieved
        in the most recent retrieval.  Call this after each episode completes.

        In eval phase this is a no-op: Q-values and memories stay frozen.

        Args:
            success: whether the agent succeeded on this episode
            retrieved_memories: explicit list of memories to update (if None,
                                uses the memories from the last memrl retrieval)
        """
        if self._memrl_phase == "eval":
            return

        if retrieved_memories is not None:
            targets = retrieved_memories
        else:
            id_set = set(self._memrl_last_retrieved_ids)
            targets = [m for m in self.memories if id(m) in id_set]

        if not targets:
            return

        reward = self._memrl_success_reward if success else self._memrl_failure_reward
        alpha = self._memrl_alpha
        gamma = self._memrl_gamma

        for mem in targets:
            old_q = mem.q_value
            target = reward + gamma * 0.0  # single-step, no next_max_q
            new_q = (1.0 - alpha) * old_q + alpha * target
            if self._memrl_q_floor is not None:
                new_q = max(self._memrl_q_floor, new_q)
            mem.q_value = new_q
            mem.q_visits += 1
            mem.reward_ma = (1.0 - alpha) * mem.reward_ma + alpha * reward

        self.save_memories()

    def memrl_get_last_retrieved(self) -> List["EpisodeMemory"]:
        """Return the memories from the most recent memrl retrieval (by object identity)."""
        id_set = set(self._memrl_last_retrieved_ids)
        return [m for m in self.memories if id(m) in id_set]

    @staticmethod
    def _get_bm25_doc_text(mem: "EpisodeMemory") -> str:
        """Text used as BM25 document: query + key insights."""
        parts = [mem.query or ""]
        if getattr(mem, "key_insights", None):
            parts.append(str(mem.key_insights))
        return " ".join(parts)

    def _bm25_scores(self, query: str, candidate_memories: List[EpisodeMemory]) -> List[Tuple[float, EpisodeMemory]]:
        """
        Score candidate memories with BM25. Returns list of (score, memory) sorted by score descending.
        Uses k1=1.5, b=0.75.
        """
        if not candidate_memories:
            return []
        k1 = 1.5
        b = 0.75
        doc_tokens = [_tokenize(self._get_bm25_doc_text(m)) for m in candidate_memories]
        query_tokens = _tokenize(query)
        if not query_tokens:
            return [(0.0, m) for m in candidate_memories]
        N = len(candidate_memories)
        doc_lens = [len(t) for t in doc_tokens]
        avgdl = sum(doc_lens) / N if N else 0
        if avgdl == 0:
            return [(0.0, m) for m in candidate_memories]
        # document frequency: number of docs containing term
        df = {}
        for toks in doc_tokens:
            for t in set(toks):
                df[t] = df.get(t, 0) + 1
        # IDF: log((N - df + 0.5) / (df + 0.5) + 1)
        idf = {}
        for t in set(query_tokens):
            dft = df.get(t, 0)
            idf[t] = math.log((N - dft + 0.5) / (dft + 0.5) + 1.0)
        # score each doc
        results = []
        for i, mem in enumerate(candidate_memories):
            toks = doc_tokens[i]
            len_d = doc_lens[i]
            tf_map = {}
            for t in toks:
                tf_map[t] = tf_map.get(t, 0) + 1
            score = 0.0
            for t in query_tokens:
                if t not in tf_map:
                    continue
                tf = tf_map[t]
                num = tf * (k1 + 1)
                denom = tf + k1 * (1 - b + b * len_d / avgdl)
                score += idf.get(t, 0) * (num / denom)
            results.append((score, mem))
        results.sort(key=lambda x: x[0], reverse=True)
        return results

    def _extract_insights_from_episode(self, episode_data: Dict) -> Tuple[List[str], List[str], str, List[Dict]]:
        """
        Use GPT-4o to analyze an episode with truncated history.
        """
        try:
            # Create a condensed version of interaction history
            condensed_history = []
            seen_schemas = False
            seen_column_meanings = False
            
            for turn in episode_data.get("interaction_history", []):
                turn_summary = {
                    "turn": turn.get("turn"),
                    "function": turn.get("function_name"),
                    "action": turn.get("action", "")[:200],  # Truncate action
                }
                
                # Handle different function types
                func_name = turn.get("function_name", "")
                
                if func_name == "get_schema":
                    if not seen_schemas:
                        turn_summary["observation"] = "Retrieved database schema (truncated)"
                        seen_schemas = True
                    else:
                        continue  # Skip duplicate schema calls
                        
                elif func_name == "get_all_column_meanings":
                    if not seen_column_meanings:
                        turn_summary["observation"] = "Retrieved column meanings (truncated)"
                        seen_column_meanings = True
                    else:
                        continue  # Skip duplicate calls
                        
                elif func_name == "execute":
                    # Keep SQL and first few lines of result
                    obs = turn.get("observation", "")
                    lines = obs.split('\n')[:5]  # First 5 lines only
                    turn_summary["sql"] = turn.get("function_args", {}).get("sql", "")[:500]
                    turn_summary["observation"] = '\n'.join(lines)
                    
                elif func_name == "ask":
                    # Keep questions and answers but truncated
                    turn_summary["question"] = turn.get("function_args", {}).get("question", "")
                    obs = turn.get("observation", "")
                    turn_summary["user_response"] = obs.split("[SYSTEM NOTE")[0][:300]
                    
                elif func_name == "submit":
                    # Keep full submission (important for analysis)
                    turn_summary["sql"] = turn.get("function_args", {}).get("sql", "")
                    turn_summary["observation"] = turn.get("observation", "")[:500]
                    
                else:
                    # For other functions, just keep brief summary
                    obs = turn.get("observation", "")
                    turn_summary["observation"] = obs.split("[SYSTEM NOTE")[0][:200]
                
                condensed_history.append(turn_summary)
            
            # Convert to JSON with limited depth
            interaction_summary = json.dumps(condensed_history, indent=2, ensure_ascii=False)
            
            # Further truncate if still too long
            max_chars = 50000  # Roughly 12-15k tokens
            if len(interaction_summary) > max_chars:
                # Take first and last portions
                interaction_summary = (
                    interaction_summary[:max_chars//2] + 
                    "\n\n... [MIDDLE TRUNCATED] ...\n\n" + 
                    interaction_summary[-max_chars//2:]
                )
            
            reward = episode_data.get("reward", 0)
            phase1 = episode_data.get("phase1_completed", False)
            phase2 = episode_data.get("phase2_completed", False)
            query_text = episode_data.get("query", "")

            system_prompt = (
                "You are an expert LLM coach analyzing the behavior of an autonomous SQL reasoning agent.\n"
                "The agent can operate in two contexts:\n"
                "  • **Environment tools**: execute, get_schema, get_all_column_meanings, "
                "get_column_meaning, get_all_external_knowledge_names, get_knowledge_definition, "
                "get_all_knowledge_definitions.\n"
                "  • **User tools**: ask (ask clarification), submit (final submission).\n\n"
                "Your goal is to extract reasoning insights that help the agent learn *how to plan tool usage* "
                "based on the query type and difficulty.\n\n"
                "You will analyze one complete episode that includes:\n"
                " - The query and reward results.\n"
                " - A chronological record of the agent's tool calls and observations.\n\n"
                "Your analysis must address:\n"
                "1. **Success Strategies** – short bullet points (2–4) summarizing what the agent did right.\n"
                "2. **Failure Reasons** – short bullet points (2–4) describing what went wrong.\n"
                "3. **Key Insights** – a concise paragraph that integrates:\n"
                "   • Whether the query was **read-only** or **CRUD**.\n"
                "   • Whether it was **easy** or **difficult**.\n"
                "   • The agent’s **behavioral mode**: conservative (asks user clarifications) "
                "or aggressive (experiments and self-corrects).\n"
                "   • Guidance for future similar queries: when to clarify vs. when to explore.\n\n"
                "Additionally, extract **info_gaps** resolved in this episode. Only include a gap if:\n"
                " - The agent explicitly used `ask(...)` to request clarification, AND\n"
                " - The user answered clearly with information that changed SQL semantics or plan.\n"
                "For each gap, emit a compact object:\n"
                "{\n"
                '  "gap_key": "<normalized label like bin_boundaries|metric_definition|time_window|join_key|null_handling|stdev_variant|timezone>",\n'
                '  "agent_question": "<short paraphrase of ask()>",\n'
                '  "user_answer": "<short distilled answer>",\n'
                '  "why_important": "<one sentence on how it affects SQL>",\n'
                '  "resolution_signature": "<normalized key:value pairs, e.g., bins=low<50,mid50-80,high>80>",\n'
                '  "confidence": "low|medium|high",\n'
                '  "scope": "query_specific|reusable"\n'
                "}\n\n"
                "Respond in **JSON only**:\n"
                "{\n"
                '  "success_strategies": ["..."],\n'
                '  "failure_reasons": ["..."],\n'
                '  "key_insights": "...",\n'
                '  "info_gaps_resolved": [\n'
                '    {\n'
                '      "key": "snake_case label describing the gap. Prefer one of: '
                'classification_scheme, metric_definition, grouping_rules, bin_boundaries, '
                'time_window, join_keys, null_handling, deduplication_rule, filter_scope, '
                'timezone_granularity. If none fit, use a precise, custom snake_case label '
                '(e.g., stdev_variant, sampling_ratio, outlier_policy). Do NOT use generic '
                'values like \\"other\\".",\n'
                '      "question": "short agent question",\n'
                '      "user_answer": "short canonical answer",\n'
                '      "why_useful": "how it changed SQL/logic",\n'
                '      "used_in": "brief evidence (e.g., final SQL CASE bins)",\n'
                '      "scope": "generalizable | this_query_only",\n'
                '      "confidence": "high | medium | low"\n'
                '    }\n'
                '  ]\n'
                "}"
            )

            user_prompt = (
                f"Query: {query_text}\n\n"
                f"Episode Info:\n"
                f"- Reward: {reward}\n"
                f"- Phase 1 Completed: {phase1}\n"
                f"- Phase 2 Completed: {phase2}\n\n"
                f"Condensed Interaction History:\n{interaction_summary}"
            )

            response = self.client.chat.completions.create(
                model="gpt-4o-akozubek",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.4,
                max_tokens=2000,
            )

            raw_content = response.choices[0].message.content.strip()

            # Clean possible ```json ... ``` wrappers
            cleaned = re.sub(r"^```(?:json)?|```$", "", raw_content, flags=re.MULTILINE).strip()

            try:
                result = json.loads(cleaned)
            except json.JSONDecodeError:
                print("⚠️ GPT output was not valid JSON. Raw content below:")
                print(raw_content)
                result = {"success_strategies": [], 
                          "failure_reasons": ["JSON parsing failed"], 
                          "key_insights": raw_content,
                          "info_gaps": []
                          }

            success_strategies = result.get("success_strategies", [])
            failure_reasons = result.get("failure_reasons", [])
            key_insights = result.get("key_insights", "")
            info_gaps_resolved = result.get("info_gaps_resolved", [])

            return success_strategies, failure_reasons, key_insights, info_gaps_resolved

        except Exception as e:
            import traceback
            print("❌ Exception in _extract_insights_from_episode:")
            print(traceback.format_exc())
            return [], ["LLM insight extraction failed"], "Failed to generate insights from GPT", []

    
    def add_memory(self, episode_data: Dict, query: str):
        """
        Add a new episode to memory (online episodes with outcomes/insights).
        """
        # Extract insights
        success_strategies, failure_reasons, key_insights, info_gaps_resolved = self._extract_insights_from_episode(episode_data)
        
        # Determine if this is a positive example
        phase1_completed = episode_data.get("phase1_completed", False)
        phase2_completed = episode_data.get("phase2_completed", False)
        is_positive = phase1_completed or phase2_completed
        
        # Create memory entry
        memory = EpisodeMemory(
            idx=episode_data["idx"],
            query=query,
            interaction_history=episode_data.get("interaction_history", []),
            reward=episode_data.get("reward", 0),
            phase1_completed=phase1_completed,
            phase2_completed=phase2_completed,
            success_strategies=success_strategies,
            failure_reasons=failure_reasons,
            key_insights=key_insights,
            is_positive=is_positive,
            info_gaps_resolved=info_gaps_resolved
        )
        
        # Get query-only embedding for retrieval
        query_text = memory.get_query_for_embedding()
        memory.query_embedding = self._get_embedding(query_text)
        
        # Add to memories
        self.memories.append(memory)
        
        # Prune if exceeds max
        if len(self.memories) > self.max_memories:
            # Keep most recent and most successful
            self.memories.sort(key=lambda m: ((m.reward or 0), m.timestamp), reverse=True)
            self.memories = self.memories[:self.max_memories]
        
        # Save to disk
        self.save_memories()

    # ------- Cold-start: add episodes with full turns but no outcomes/insights -------
    def add_memory_cold_start(self, episode_data: Dict, query: str):
        """
        Add a cold-start episode to memory:
        - Keep full interaction_history (tool calls, including SQL and observations).
        - Leave outcomes/insights blank/None.
        """
        memory = EpisodeMemory(
            idx=episode_data["idx"],
            query=query,
            interaction_history=episode_data.get("interaction_history", []),
            reward=None,
            phase1_completed=None,
            phase2_completed=None,
            success_strategies=[],
            failure_reasons=[],
            key_insights="",
            is_positive=False,
            info_gaps_resolved=[]
        )
        memory.query_embedding = self._get_embedding(memory.get_query_for_embedding())
        self.memories.append(memory)
        if len(self.memories) > self.max_memories:
            self.memories = self.memories[-self.max_memories:]
        self.save_memories()
    
    def retrieve_relevant_memories(
        self, 
        query: str, 
        k: Optional[int] = None,
        positive_only: bool = True
    ) -> List[EpisodeMemory]:
        """
        Retrieve top-k most relevant memories for a query.
        """
        if not self.memories:
            return []

        k = k or self.top_k

        candidate_memories = self.memories
        if positive_only:
            candidate_memories = [m for m in self.memories if m.is_positive]
            if not candidate_memories:
                return []

        if self.retrieval_method == "topick":
            if (
                self._topick_mem_embeddings is None
                or self._topick_mem_embeddings.shape[0] != len(self.memories)
            ):
                self._rebuild_topick_memory_index()
            if self._topick_mem_embeddings.shape[0] == 0:
                return []
            cand_num = min(self._topick_candidate_num, len(candidate_memories))
            # First pass: cosine with SentenceBERT to narrow candidates
            with torch.no_grad():
                q_emb_np = self._topick_sbert.encode(
                    [f"Query: {query}"], show_progress_bar=False
                )
            q_emb = torch.FloatTensor(q_emb_np).to(self._topick_device)
            mem_id_map = {id(m): i for i, m in enumerate(self.memories)}
            cand_global_idxs = [mem_id_map[id(m)] for m in candidate_memories]
            cand_embs = self._topick_mem_embeddings[cand_global_idxs]
            sims = torch.matmul(q_emb, cand_embs.T).squeeze(0)
            topk_vals, topk_idxs = torch.topk(sims, min(cand_num, sims.shape[0]))
            shortlist = [candidate_memories[i] for i in topk_idxs.cpu().tolist()]
            return self._topicK_retrieve(query, shortlist, k)

        if self.retrieval_method == "memoryr1":
            cand_num = min(self._memoryr1_candidate_num, len(candidate_memories))
            query_embedding = self._get_embedding(f"Query: {query}")
            similarities = []
            for memory in candidate_memories:
                if memory.query_embedding is not None:
                    sim = self._cosine_similarity(query_embedding, memory.query_embedding)
                    similarities.append((sim, memory))
            similarities.sort(key=lambda x: x[0], reverse=True)
            shortlist = [mem for _, mem in similarities[:cand_num]]
            if not shortlist:
                return []
            return self._memoryr1_retrieve(query, shortlist, k)

        if self.retrieval_method == "memento":
            cand_num = min(self._memento_candidate_num, len(candidate_memories))
            query_embedding = self._get_embedding(f"Query: {query}")
            similarities = []
            for memory in candidate_memories:
                if memory.query_embedding is not None:
                    sim = self._cosine_similarity(query_embedding, memory.query_embedding)
                    similarities.append((sim, memory))
            similarities.sort(key=lambda x: x[0], reverse=True)
            shortlist = [mem for _, mem in similarities[:cand_num]]
            if not shortlist:
                return []
            return self._memento_retrieve(query, shortlist, k)

        if self.retrieval_method == "memrl":
            cand_num = min(self._memrl_candidate_num, len(candidate_memories))
            query_embedding = self._get_embedding(f"Query: {query}")
            similarities = []
            for memory in candidate_memories:
                if memory.query_embedding is not None:
                    sim = self._cosine_similarity(query_embedding, memory.query_embedding)
                    similarities.append((sim, memory))
            similarities.sort(key=lambda x: x[0], reverse=True)
            shortlist = [mem for _, mem in similarities[:cand_num]]
            if not shortlist:
                return []
            return self._memrl_retrieve(query, shortlist, k)

        if self.retrieval_method == "bm25":
            scored = self._bm25_scores(query, candidate_memories)
            return [mem for _, mem in scored[:k]]
        # cosine
        query_embedding = self._get_embedding(f"Query: {query}")
        similarities = []
        for memory in candidate_memories:
            if memory.query_embedding is not None:
                sim = self._cosine_similarity(query_embedding, memory.query_embedding)
                similarities.append((sim, memory))
        similarities.sort(key=lambda x: x[0], reverse=True)
        return [mem for _, mem in similarities[:k]]

    # ---------------- Helper to detect cold-start memories ----------------
    @staticmethod
    def _is_cold_start_memory(mem: EpisodeMemory) -> bool:
        # Minimal, robust detection: reward and both phase flags are None.
        return (
            isinstance(mem, EpisodeMemory)
            and mem.reward is None
            and mem.phase1_completed is None
            and mem.phase2_completed is None
        )

    # ---------------- Formatter: markdown style (original) ----------------
    def format_memories_for_prompt(self, memories: List[EpisodeMemory]) -> str:
        """
        Format retrieved memories for the agent prompt.

        Requirement: "Formatter unchanged means comparing to online memories.
        Keep it the same but without leakage information like positive/negative, etc."

        Implementation:
        - Online memories: identical to your previous rich format (POSITIVE/NEGATIVE tags, outcomes, insights).
        - Cold-start memories: SAME structure (turns printed), but we OMIT:
          * POSITIVE/NEGATIVE tags in header
          * Outcome/Why Positive/Why Negative lines
          * What Worked / What Failed
          * Key Insights
          * Info Gaps
        """
        if not memories:
            return ""
        
        formatted = []
        
        for mem_idx, mem in enumerate(memories, 1):
            is_cold = self._is_cold_start_memory(mem)

            # ----- Header line -----
            if is_cold:
                # No POSITIVE/NEGATIVE tag for cold-start
                formatted.append(f"### Past Experience {mem_idx} ###\n")
            else:
                example_type = "POSITIVE EXAMPLE ✓" if mem.is_positive else "NEGATIVE EXAMPLE ✗"
                formatted.append(f"### Past Experience {mem_idx} [{example_type}] ###\n")

            formatted.append(f"User's Question: {mem.query}\n")
            
            # ----- Turn-by-turn (always shown) -----
            for turn in mem.interaction_history:
                turn_num = turn.get("turn", 0)
                thought = turn.get("thought", "")
                function_name = turn.get("function_name", "")
                function_args = turn.get("function_args", {})
                observation = turn.get("observation", "")
                
                if function_name in ["error", "none", "no_action"]:
                    continue
                
                formatted.append(f"**Turn {turn_num}:**")
                formatted.append(f"Agent: {thought}\n")
                
                # Function call lines (kept identical)
                if function_name == "execute":
                    sql = function_args.get("sql", "")
                    formatted.append(f'[Function Call: execute("{sql}")]\n')
                elif function_name == "submit":
                    sql = function_args.get("sql", "")
                    formatted.append(f'[Function Call: submit("{sql}")]\n')
                elif function_name == "ask":
                    question = function_args.get("question", "")
                    formatted.append(f'[Function Call: ask("{question}")]\n')
                elif function_name == "get_column_meaning":
                    table = function_args.get("table_name", "")
                    column = function_args.get("column", "")
                    formatted.append(f'[Function Call: get_column_meaning("{table}", "{column}")]\n')
                elif function_name == "get_knowledge_definition":
                    knowledge = function_args.get("knowledge_name", "")
                    formatted.append(f'[Function Call: get_knowledge_definition("{knowledge}")]\n')
                elif function_name == "get_schema":
                    formatted.append(f"[Function Call: get_schema()]\n")
                elif function_name == "get_all_column_meanings":
                    formatted.append(f"[Function Call: get_all_column_meanings()]\n")
                elif function_name == "get_all_external_knowledge_names":
                    formatted.append(f"[Function Call: get_all_external_knowledge_names()]\n")
                elif function_name == "get_all_knowledge_definitions":
                    formatted.append(f"[Function Call: get_all_knowledge_definitions()]\n")
                else:
                    args_str = ', '.join([f'{k}={repr(v)}' for k, v in function_args.items()])
                    formatted.append(f"[Function Call: {function_name}({args_str})]\n")
                
                # Observation (kept; trimmed of system notes)
                if observation:
                    clean_obs = observation.split("[SYSTEM NOTE")[0].strip()
                    clean_obs = clean_obs.split("\n\n[SYSTEM NOTE")[0].strip()
                    clean_obs = ' '.join(clean_obs.split('\n')[:5])
                    formatted.append(f"Observation: {clean_obs}\n")
            
            # ----- Outcome/insights section -----
            if not is_cold:
                # Show full outcome & insights ONLY for online memories
                outcome = "Success" if (mem.reward or 0) > 0 else "Failed"
                formatted.append(f"\n**Outcome**: {outcome}")
                
                if mem.is_positive:
                    phases = []
                    if mem.phase1_completed:
                        phases.append("Phase 1")
                    if mem.phase2_completed:
                        phases.append("Phase 2")
                    formatted.append(f"**Why Positive**: Completed {' and '.join(phases) if phases else '—'}")
                else:
                    formatted.append(f"**Why Negative**: Failed to complete Phase 1 and Phase 2")

                if mem.success_strategies:
                    formatted.append(f"**What Worked**: {', '.join(mem.success_strategies)}")

                if (not (mem.phase1_completed and mem.phase2_completed)) and mem.failure_reasons:
                    formatted.append(f"**What Failed**: {', '.join(mem.failure_reasons)}")

                formatted.append(f"**Key Insights**: {mem.key_insights}")
                
                gaps = getattr(mem, "info_gaps_resolved", [])
                if gaps:
                    formatted.append("**Info Gaps Resolved:**")
                    for gap in gaps[:5]:
                        key = (gap.get("key") or gap.get("gap_key") or "unknown_key")
                        ans = (gap.get("user_answer") or "").strip()
                        why = (gap.get("why_useful") or gap.get("why_important") or "").strip()
                        used_in = (gap.get("used_in") or gap.get("resolution_signature") or "").strip()
                        conf = gap.get("confidence", "medium")
                        bullet = f"- {key}: {ans}"
                        tail = []
                        if why:
                            tail.append(why)
                        if used_in:
                            tail.append(f"used in {used_in}")
                        if tail:
                            bullet += f" — {'; '.join(tail)}"
                        bullet += f". (confidence: {conf})"
                        formatted.append(bullet)

            formatted.append(f"\n### End Past Experience {mem_idx} ###\n")
        
        return "\n".join(formatted)

    # ---------------- Formatter: XML-tag format matching the demo ----------------
    def format_memories_as_demo(self, memories: List[EpisodeMemory]) -> str:
        """
        Format retrieved memories using the same <thought>/<interaction_object>/<action>
        XML-tag format as the demo in prompts0.py, so the model sees a consistent
        format between the demo and injected memories.

        Memory turns store: thought, interaction_object, action, observation.
        """
        if not memories:
            return ""

        formatted = []

        for mem_idx, mem in enumerate(memories, 1):
            is_cold = self._is_cold_start_memory(mem)

            if is_cold:
                formatted.append(f"### Past Experience {mem_idx} ###\n")
            else:
                example_type = "POSITIVE EXAMPLE" if mem.is_positive else "NEGATIVE EXAMPLE"
                formatted.append(f"### Past Experience {mem_idx} [{example_type}] ###\n")

            formatted.append(f"User's Question: {mem.query}\n")

            for turn in mem.interaction_history:
                thought = turn.get("thought", "")
                interaction_object = turn.get("interaction_object", "")
                action = turn.get("action", "")
                observation = turn.get("observation", "")

                if not action or action.lower() in ("none", "no_action", "error"):
                    continue

                formatted.append(f"<thought>\n{thought}\n</thought>")
                formatted.append(f"<interaction_object>\n{interaction_object}\n</interaction_object>")
                formatted.append(f"<action>\n{action}\n</action>\n")

                if observation:
                    clean_obs = observation.split("[SYSTEM NOTE")[0].strip()
                    clean_obs = clean_obs.split("\n\n[SYSTEM NOTE")[0].strip()
                    obs_lines = clean_obs.split('\n')[:5]
                    formatted.append(f"Observation: {' '.join(obs_lines)}\n")

            if not is_cold:
                outcome = "Success" if (mem.reward or 0) > 0 else "Failed"
                formatted.append(f"\n**Outcome**: {outcome}")

                if mem.success_strategies:
                    formatted.append(f"**What Worked**: {', '.join(mem.success_strategies)}")

                if (not (mem.phase1_completed and mem.phase2_completed)) and mem.failure_reasons:
                    formatted.append(f"**What Failed**: {', '.join(mem.failure_reasons)}")

                formatted.append(f"**Key Insights**: {mem.key_insights}")

            formatted.append(f"\n### End Past Experience {mem_idx} ###\n")

        return "\n".join(formatted)

        
    def save_memories(self):
        """Save memories to disk."""
        parent = os.path.dirname(self.memory_file)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(self.memory_file, 'w') as f:
            data = {
                "memories": [mem.to_dict() for mem in self.memories],
                "metadata": {
                    "total_memories": len(self.memories),
                    "last_updated": datetime.now().isoformat()
                }
            }
            json.dump(data, f, indent=2)
    
    def load_memories(self):
        """Load memories from disk."""
        if not os.path.exists(self.memory_file):
            return
        
        try:
            with open(self.memory_file, 'r') as f:
                data = json.load(f)
                self.memories = [
                    EpisodeMemory.from_dict(mem_data)
                    for mem_data in data.get("memories", [])
                ]
            print(f"Loaded {len(self.memories)} memories from {self.memory_file}")
        except Exception as e:
            print(f"Error loading memories: {e}")
            self.memories = []
    
    def get_statistics(self) -> Dict:
        """Get memory system statistics."""
        if not self.memories:
            return {
                "total_memories": 0,
                "success_rate": 0,
                "avg_reward": 0
            }
        
        # Treat None reward as 0 for stats
        successful = sum(1 for m in self.memories if (m.reward or 0) > 0)
        total_reward = sum((m.reward or 0) for m in self.memories)
        positive_examples = sum(1 for m in self.memories if m.is_positive)
        
        denom = len(self.memories)
        return {
            "total_memories": denom,
            "successful_episodes": successful,
            "failed_episodes": denom - successful,
            "success_rate": successful / denom if denom else 0,
            "avg_reward": total_reward / denom if denom else 0,
            "phase1_completion_rate": sum(1 for m in self.memories if (m.phase1_completed or False)) / denom if denom else 0,
            "phase2_completion_rate": sum(1 for m in self.memories if (m.phase2_completed or False)) / denom if denom else 0,
            "positive_examples": positive_examples,
            "negative_examples": denom - positive_examples,
            "positive_rate": positive_examples / denom if denom else 0
        }

    def retrieve_top_k_candidates(self, query: str, k_candidates: int = 50) -> List[EpisodeMemory]:
        """
        Retrieve top-k candidates. Uses cosine similarity, BM25, TopicK, or
        Memory-R1 (learned selector) depending on retrieval_method.
        """
        if not self.memories:
            return []

        if self.retrieval_method == "topick":
            return self.retrieve_relevant_memories(query, k=k_candidates)

        if self.retrieval_method == "memoryr1":
            return self.retrieve_relevant_memories(query, k=k_candidates)

        if self.retrieval_method == "memento":
            return self.retrieve_relevant_memories(query, k=k_candidates)

        if self.retrieval_method == "memrl":
            return self.retrieve_relevant_memories(query, k=k_candidates)

        if self.retrieval_method == "bm25":
            scored = self._bm25_scores(query, self.memories)
            return [mem for _, mem in scored[:k_candidates]]
        # cosine
        query_embedding = self._get_embedding(f"Query: {query}")
        similarities = []
        for memory in self.memories:
            if memory.query_embedding is not None:
                sim = self._cosine_similarity(query_embedding, memory.query_embedding)
                similarities.append((sim, memory))
        similarities.sort(key=lambda x: x[0], reverse=True)
        return [mem for _, mem in similarities[:k_candidates]]
