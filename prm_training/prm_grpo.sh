#!/usr/bin/env bash
set -euo pipefail

##############################################
# PRM GRPO training with verl on 2 GPUs     #
##############################################

# ==== PATHS (edit these) ====

TRAIN_PARQUET="./data/rl_new/train.parquet"
VAL_PARQUET="./data/rl_new/val.parquet"

# SFT checkpoint directory (output_dir from your run_sft.sh)
SFT_CKPT="/path/to/checkpoints/prm_sft"

# Reward function file
REWARD_FN_PATH="./prm_training/prm_reward.py"

PROJECT_NAME="prm_grpo_project"
EXPERIMENT_NAME="prm_grpo_run_new_harsh_format3"

# Use 4 GPUs
export CUDA_VISIBLE_DEVICES=0,1,2,3

echo "========== PRM GRPO CONFIG =========="
echo "TRAIN_PARQUET     = ${TRAIN_PARQUET}"
echo "VAL_PARQUET       = ${VAL_PARQUET}"
echo "SFT_CKPT          = ${SFT_CKPT}"
echo "REWARD_FN_PATH    = ${REWARD_FN_PATH}"
echo "CUDA_VISIBLE_DEVICES = ${CUDA_VISIBLE_DEVICES}"
echo "====================================="
echo

python -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  \
  data.train_files="${TRAIN_PARQUET}" \
  data.val_files="${VAL_PARQUET}" \
  data.prompt_key=prompt \
  data.train_batch_size=64 \
  data.val_batch_size=64 \
  data.max_prompt_length=4096 \
  data.max_response_length=768 \
  data.filter_overlong_prompts=True \
  \
  actor_rollout_ref.model.path="${SFT_CKPT}" \
  actor_rollout_ref.model.trust_remote_code=True \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  \
  actor_rollout_ref.actor.optim.lr=5e-7 \
  actor_rollout_ref.actor.ppo_mini_batch_size=16 \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=12000 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.01 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.entropy_coeff=0.0 \
  actor_rollout_ref.actor.grad_clip=1.0 \
  actor_rollout_ref.actor.entropy_adv_alpha=0.01 \
  actor_rollout_ref.actor.entropy_adv_kappa=2.0 \
  \
  actor_rollout_ref.actor.fsdp_config.param_offload=True \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.ref.fsdp_config.param_offload=False \
  \
  actor_rollout_ref.rollout.temperature=0.7 \
  actor_rollout_ref.rollout.top_p=0.9 \
  \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
  actor_rollout_ref.rollout.enforce_eager=False \
  actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.rollout.free_cache_engine=True \
  \
  trainer.project_name="${PROJECT_NAME}" \
  trainer.experiment_name="${EXPERIMENT_NAME}" \
  trainer.total_epochs=3 \
  trainer.n_gpus_per_node=4 \
  trainer.nnodes=1 \
  trainer.save_freq=50 \
  trainer.max_actor_ckpt_to_keep=1 \
  trainer.max_critic_ckpt_to_keep=1 \
  trainer.test_freq=50 \
  trainer.val_before_train=True \
  trainer.log_val_generations=10 \
  trainer.rollout_data_dir="/path/to/checkpoints/prm_grpo/${EXPERIMENT_NAME}/rollouts" \
  trainer.use_legacy_worker_impl=disable \
  trainer.logger=[console,tensorboard,wandb] \
  trainer.default_local_dir="/path/to/checkpoints/prm_grpo/${EXPERIMENT_NAME}" \
  \
  reward_model.enable=False \
  custom_reward_function.path="${REWARD_FN_PATH}" \
  custom_reward_function.name=compute_score

echo "[GRPO] Launched GRPO training – check logs/checkpoints under ./outputs/prm_sft/${EXPERIMENT_NAME}"



# chmod +x prm_grpo.sh
# ./prm_grpo.sh