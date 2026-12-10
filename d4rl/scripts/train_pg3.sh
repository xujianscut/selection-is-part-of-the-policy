#!/bin/bash
# revision: PG seeds 3,4 on the five tasks (alpha from PG Table 6, KL); GPUs 3 4 5
source $WORKDIR/env.sh
cd $WORKDIR/PG
gpus=(3 4 5); i=0
for s in 3 4; do for spec in "kitchen kitchen-partial-v0 1.0" "maze2d maze2d-large-v1 0.1" "kitchen kitchen-mixed-v0 1.0" "antmaze antmaze-medium-play-v2 1.0" "antmaze antmaze-large-play-v2 50.0"; do
  set -- $spec
  g=${gpus[$((i % 3))]}; i=$((i+1))
  test -f checkpoint/DV/$2/$s/model_1000000.pkl || { echo "skip $2 s$s (no DV ckpt)"; continue; }
  test -f logs/pg_${2}_s${s}.log && { echo "exists $2 s$s"; continue; }
  CUDA_VISIBLE_DEVICES=$g nohup python pg_d4rl_$1.py --env_name $2 --seed $s --alpha $3 > logs/pg_${2}_s${s}.log 2>&1 < /dev/null &
  echo "launched $2 s$s gpu$g"
done; done
