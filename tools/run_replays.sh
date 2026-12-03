#!/bin/bash
# Open-loop replays on the recorded Raw chunk streams of the test episodes (run when each Raw run is complete).
source "$(dirname "$0")/env.sh"
cd $PROJ/code
mkdir -p $DATA/results/replay
for d in 0 2; do
  run=$DATA/results/main/raw_d${d}_n0.0
  until [ "$(ls $run/episodes/*.done 2>/dev/null | wc -l)" -ge 400 ]; do sleep 60; done
  for mode in frontier sweep; do
    echo "$(date +%T) replay d=$d mode=$mode"
    OMP_NUM_THREADS=1 $PROJ/envs/libero/bin/python -m experiments.offline_replay $run \
      $DATA/results/replay/${mode}_d${d}.json --max_eps 400 --mode $mode > $DATA/results/replay/${mode}_d${d}.log 2>&1
  done
done
echo "$(date +%T) REPLAYS DONE"
