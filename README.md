# MERIT: Dual-Level Long-Term Memory for Text-to-SQL Agents

Reference implementation for the paper
[**Learning to Retrieve: Dual-Level Long-Term Memory for Text-to-SQL Agents**](https://arxiv.org/abs/2606.00547).

MERIT maintains two long-term memory banks and learns a retrieval policy for each:

- **Episode-level memory** — full past trajectories, retrieved at episode start for global
  strategic guidance and optimized with terminal task reward.
- **Turn-level memory** — compact state–action–observation snippets, retrieved before each turn
  for local hints and optimized with dense rewards from a **Process Reward Model (PRM)**.

Both levels use a two-stage pipeline: embedding-based candidate generation followed by an
RL-trained (PPO) selector. Experiments are run on **BIRD-Interact** (in-domain) and
**Spider2-Snow** (cross-benchmark transfer).

> This code builds on the BIRD-Interact agentic evaluation environment (a PostgreSQL
> Database Env + a User Simulator Env, with a per-task interaction budget).

## Repository Structure

```
.
├── src/                         # Core library
│   ├── envs/                    #   Database Env + User Simulator Env
│   ├── memory/                  #   Episode-/turn-level memory + dual-memory PPO (Ray)
│   ├── llm_utils/               #   LLM/agent providers and API utilities
│   ├── utils/                   #   Data loading, PG naming, Ray helpers
│   └── config/                  #   DB config
├── experiments/                 # Training/inference entrypoints (Ray + text-completion)
│   ├── ppo_dual_memory_trainer_text_completion_ray.py    # MERIT dual-level training
│   ├── ppo_episode_memory_trainer_text_completion_ray.py # episode-level training
│   ├── ppo_step_memory_trainer_text_completion_ray.py    # turn-level training
│   └── inference_dual_memory_text_completion_ray.py      # MERIT inference
├── prm_training/                # PRM data prep, SFT, GRPO, and evaluation
├── data_augmentation/           # Execution-grounded SQL-first data augmentation
├── preprocessing/               # Dataset SQL fixes + TopicK topic-knowledge prep
├── analysis/                    # Result plotting and pass@k analysis
├── baselines/                   # Comparison baselines
├── scripts/                     # Launchers (run_*.sh) + submission-conversion helper
├── data/                        # Data-prep scripts (datasets not included — placeholder)
├── checkpoints/                 # Trained artifacts (not included — placeholder)
└── requirements.txt             # Python dependencies
```

Datasets, database dumps, and trained checkpoints are **not** included. `data/` and
`checkpoints/` are placeholders — see their local `README.md` files.

## Quick Start

### 1. Data preparation

```bash
cd data
git clone https://huggingface.co/datasets/birdsql/bird-interact-lite
# Combine with GT fields (contact the BIRD team for access) using combine_datasets.py.
```

### 2. Environment setup

1. Create the Python environment: `pip install -r requirements.txt` (Python 3.10;
   requires a `postgresql-client` install for `psql` / `createdb` / `dropdb`).
2. Download the PostgreSQL database dumps
   ([Google Drive](https://drive.google.com/file/d/1KABce6czIqL9kMyIX7i-_A0CIQoDnmyW/view)),
   move them into the repo root, and rename the folder to `postgre_table_dumps`.
3. Bring up a local PostgreSQL 14 instance and restore the dumps into it, then point the
   `--db_host` / `--db_port` flags in the launcher scripts at that instance.

### 3. API configuration

- OpenAI / third-party: set `base_url` and `api_key` in `src/llm_utils/config_openai.py`.
- Azure: configure `src/llm_utils/config_azure.py`.

## Pipeline

Run all commands from the repository root (the launchers set `PYTHONPATH=$(pwd)`).

### 1. Data augmentation

Execution-grounded, SQL-first augmentation of the training tasks.

```bash
bash data_augmentation/augment_auto.sh    # SQL-level perturbation + NL generation
bash data_augmentation/augment_verify.sh  # verification / filtering
```

### 2. PRM training

Train the Process Reward Model that provides the dense, turn-level reward: SFT followed by GRPO.

```bash
bash prm_training/prm_sft.sh
bash prm_training/prm_grpo.sh
```

### 3. Dual-level memory (MERIT)

The memory bank is built on the fly during selector training and inference — each run writes
episode-/turn-level memories via `add_memory`, so there is no separate collection step.

```bash
# Train the retrieval selectors (memory bank is populated during these runs)
bash scripts/run_experiment_episode_ppo_ray_new.sh   # episode-level selector (terminal reward)
bash scripts/run_experiment_step_ppo_ray.sh          # turn-level selector (PRM dense reward)
bash scripts/run_experiment_dual_ppo_ray.sh          # dual-level (episode + turn)

# Inference with dual-level memory
bash scripts/run_inference_dual_ray.sh
```

Point the `MODEL_PATH` / `CKPT` variables in these scripts at your own checkpoint locations
(see `checkpoints/README.md`).
