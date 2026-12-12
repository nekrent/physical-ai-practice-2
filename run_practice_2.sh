#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results
for run in baseline max_iters_500 box_target_strong qpos_strong box_target_weak; do
  args=(--exp_name "$run" --seed 1 --num_envs 4096)
  case "$run" in
    max_iters_500) args+=(--max_iters 500);;
    box_target_strong) args+=(--box_target 40);;
    qpos_strong) args+=(--robot_target_qpos 30);;
    box_target_weak) args+=(--box_target 4);;
  esac
  python3 -u train.py "${args[@]}" | tee "results/${run}_train.log"
  ckpt=$(python3 -c 'from pathlib import Path; import sys; print(max(Path("logs",sys.argv[1]).glob("model_*.pt"),key=lambda p:int(p.stem.split("_")[-1])))' "$run")
  python3 -u inference.py --checkpoint "$ckpt" --episodes 10 --seed 42 --record "results/${run}.mp4" | tee "results/${run}_eval.log"
done
