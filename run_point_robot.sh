#!/usr/bin/env bash
# Point-Robot reproduction pipeline (CERTAIN, ICML'25), torch version.
# Stages: SAC behavior policies + trajectory collection -> encoder/uncertainty pretraining -> policy training.
#
# Stage 1 is seed-independent and writes one shared dataset (REGEN_DATA=0 reuses it).
# ALGOS is comma-separated (CLASSIFIER,FOCAL); SEEDS is comma-separated and forks one process per seed.
set -euo pipefail
cd "$(dirname "$0")"

CONFIG=./configs/point-robot.json
GPU=${GPU:-0}
SEEDS=${SEEDS:-0,1}
ALGOS=${ALGOS:-CLASSIFIER}
REGEN_DATA=${REGEN_DATA:-1}
LOGDIR=./run_logs
mkdir -p $LOGDIR
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

if [ "$REGEN_DATA" = "1" ]; then
    echo "[1/3] SAC behavior policies + sampled trajectories (20 tasks)   $(date)"
    uv run python policy_train.py --config $CONFIG --gpu $GPU --n_workers 10 2>&1 | tee $LOGDIR/1_policy_train.log
else
    echo "[1/3] reusing the dataset on disk (REGEN_DATA=1 to rebuild)"
fi

for ALGO in ${ALGOS//,/ }; do
    algo=$(echo "$ALGO" | tr '[:upper:]' '[:lower:]')
    # pretrained_agent_path in $CONFIG is logs/point-robot/pre/${algo}_mix_z0_hvar_pre
    echo "[2/3] $ALGO pretrain encoder + uncertainty net, seeds $SEEDS   $(date)"
    uv run python launch_experiment.py $CONFIG --exp_name pre/${algo}_mix_z0_hvar_pre --gpu $GPU --seed $SEEDS \
        --algo_type $ALGO --pretrain true --z_strategy mean --train_z0_policy true --use_hvar true \
        2>&1 | tee $LOGDIR/2_pretrain_${algo}.log

    echo "[3/3] $ALGO policy training + one-shot eval, seeds $SEEDS      $(date)"
    uv run python launch_experiment.py $CONFIG --exp_name ${algo}_mix_z0_hvar_weighted --gpu $GPU --seed $SEEDS \
        --algo_type $ALGO --pretrain false --z_strategy weighted --train_z0_policy true --use_hvar true \
        2>&1 | tee $LOGDIR/3_policy_${algo}.log
done

echo "done $(date)"
