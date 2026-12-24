# Run log

## 2026-11-18 - stage 1, 90 degree test, full-action
- code version: b67777e
- goal: 90 deg, seed 0, 150k steps
- command: TWIST_GOAL_DEG=90 python twist.py --task train --env-id HandTwistCube-v0 --full-action-space --save-dir runs/t90_full_s0 --timesteps 150000 --eval-freq 10000 --eval-episodes 20 --seed 0
