#!/bin/bash
export CUDA_VISIBLE_DEVICES=9
source $WORKDIR/env.sh
cd $WORKDIR/PG
python latency_dv.py DV/dv_d4rl_antmaze.py --env_name antmaze-medium-play-v2 --seed 0 --mode eval
python latency_dv.py DV/dv_d4rl_kitchen.py --env_name kitchen-partial-v0 --seed 0 --mode eval
echo ALLDONE
