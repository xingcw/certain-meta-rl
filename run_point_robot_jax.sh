#!/usr/bin/env bash
# Point-Robot reproduction pipeline in JAX (certain_jax), mirroring run_point_robot.sh.
# Stages: SAC behavior policies + trajectory collection -> encoder/uncertainty
# pretraining -> policy training with one-shot evaluation.
#
# Stage 1 writes one dataset shared by every training seed (DATA_SEED picks the
# draw, REGEN_DATA=0 reuses what is on disk). SEEDS is comma-separated and the
# seeds train together on one sharded seed axis, so wall time is roughly flat in
# the number of seeds up to the chip count.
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
ALGO=${ALGO:-FOCAL}                        # FOCAL or UNICORN, the algo_params block
OUTDIR=${OUTDIR:-./logs_jax/point-robot}   # run dirs: $OUTDIR/<algo>_mix_z0_hvar_*/seed*
LOGDIR=./run_logs_jax
mkdir -p $LOGDIR

if [ "$REGEN_DATA" = "1" ]; then
    echo "[1/3] SAC behavior policies + sampled trajectories (20 tasks)   $(date)"
    uv run python -u -m certain_jax --stage datagen --config $CONFIG --data_dir $DATA_DIR \
        --seed "$DATA_SEED" 2>&1 | tee $LOGDIR/1_datagen.log
else
    echo "[1/3] reusing the dataset on disk (REGEN_DATA=1 to rebuild)"
fi

LOW=$(echo "$ALGO" | tr 'A-Z' 'a-z')
TAG=${LOW}_${SEEDS//,/-}
echo "[2/3] $ALGO pretrain encoder + uncertainty net, seeds $SEEDS   $(date)"
uv run python -u -m certain_jax --stage pretrain --algo_type "$ALGO" --config $CONFIG \
    --data_dir $DATA_DIR --logdir $OUTDIR \
    --seed "$SEEDS" --wandb_mode "$WANDB_MODE_ARG" 2>&1 | tee $LOGDIR/2_pretrain_${TAG}.log

echo "[3/3] $ALGO policy training + one-shot eval, seeds $SEEDS   $(date)"
uv run python -u -m certain_jax --stage policy --algo_type "$ALGO" --config $CONFIG \
    --data_dir $DATA_DIR --logdir $OUTDIR \
    --seed "$SEEDS" --wandb_mode "$WANDB_MODE_ARG" 2>&1 | tee $LOGDIR/3_policy_${TAG}.log

echo "done $(date)"
echo "compare against the paper with:"
echo "  uv run python report_results.py --paper_key $ALGO \\"
echo "    --glob '$OUTDIR/${LOW}_mix_z0_hvar_weighted/seed*/progress.csv'"
