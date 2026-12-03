#!/bin/bash
# Run the main test blocks in order (delay-first), each twice: the second pass retries crashed episodes.
source "$(dirname "$0")/env.sh"
export PYTHONPATH=$PROJ/openpi/third_party/libero
cd $PROJ/code
PORTS=${PORTS:-"8300*8,8301*8"}
for block in ${BLOCKS:-main_d0 main_d2 main_d4 main_noise}; do
  for pass in 1 2; do
    echo "$(date +%T) block $block pass $pass"
    $PROJ/envs/libero/bin/python -m experiments.launch --sweep sweeps/$block.json --ports "$PORTS" \
      --python $PROJ/envs/libero/bin/python
  done
done
echo "$(date +%T) ALL BLOCKS DONE"
