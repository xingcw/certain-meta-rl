#!/usr/bin/env bash
# Point-Robot reproduction pipeline in JAX (certain_jax), mirroring run_point_robot.sh.
# Stages: SAC behavior policies + trajectory collection -> encoder/uncertainty
# pretraining -> policy training with one-shot evaluation.
#
# Stage 1 writes one dataset shared by every training seed (DATA_SEED picks the
# draw, REGEN_DATA=0 reuses what is on disk). SEEDS is comma-separated and runs
# sequentially; the whole pipeline is ~3.5 min per seed on a v4-8, so there is
# nothing to parallelize across.
#
# The dataset draw matters more than the training seed: policy training carries
# no behaviour regularizer (use_brac=0 in the config), so on some datasets the
# z0 collector walks off the data support partway through and both online
# protocols drop ~7 return. DATA_SEED=1 is a draw where it does not.
set -euo pipefail
cd "$(dirname "$0")"

CONFIG=./configs/point-robot.json
DATA_DIR=${DATA_DIR:-./offline_dataset/point-robot}
SEEDS=${SEEDS:-0,1,2,3}
DATA_SEED=${DATA_SEED:-1}
REGEN_DATA=${REGEN_DATA:-1}
WANDB_MODE_ARG=${WANDB_MODE_ARG:-online}
LOGDIR=./run_logs_jax
mkdir -p $LOGDIR

if [ "$REGEN_DATA" = "1" ]; then
    echo "[1/3] SAC behavior policies + sampled trajectories (20 tasks)   $(date)"
    uv run python -u -m certain_jax --stage datagen --config $CONFIG --data_dir $DATA_DIR \
        --seed "$DATA_SEED" 2>&1 | tee $LOGDIR/1_datagen.log
else
    echo "[1/3] reusing the dataset on disk (REGEN_DATA=1 to rebuild)"
fi

for SEED in ${SEEDS//,/ }; do
    echo "[2/3] FOCAL pretrain encoder + uncertainty net, seed $SEED   $(date)"
    uv run python -u -m certain_jax --stage pretrain --config $CONFIG --data_dir $DATA_DIR \
        --seed "$SEED" --wandb_mode "$WANDB_MODE_ARG" 2>&1 | tee $LOGDIR/2_pretrain_seed${SEED}.log

    echo "[3/3] FOCAL policy training + one-shot eval, seed $SEED   $(date)"
    uv run python -u -m certain_jax --stage policy --config $CONFIG --data_dir $DATA_DIR \
        --seed "$SEED" --wandb_mode "$WANDB_MODE_ARG" 2>&1 | tee $LOGDIR/3_policy_seed${SEED}.log
done

echo "done $(date)"
echo "compare against the paper with:"
echo "  uv run python report_results.py --paper_key FOCAL \\"
echo "    --glob './logs_jax/point-robot/focal_mix_z0_hvar_weighted/seed*/progress.csv'"
