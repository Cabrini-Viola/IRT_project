#!/usr/bin/env python3
"""python cont.py MODEL.zip VECNORM.pkl SAVE_DIR STEPS [SEED]
Keep training a saved full-action agent. Goal and reward come from the TWIST_* variables."""
import copy
import json
import os
import pickle
import sys

import torch
from stable_baselines3 import HerReplayBuffer, SAC
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.utils import set_random_seed

import sac_her_pipeline as P
import twist

model_zip, vec_pkl, save_dir, steps = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0

if float(os.environ.get("TWIST_STALL", "0")) > 0:  # let hindsight replay see the stall flag
    _orig = HerReplayBuffer.__init__

    def _init(self, *a, **kw):
        kw.setdefault("copy_info_dict", True)
        _orig(self, *a, **kw)

    HerReplayBuffer.__init__ = _init

torch.set_num_threads(4)
set_random_seed(seed)
P.register_robotics_envs()
best_dir, ckpt_dir, eval_dir = (os.path.join(save_dir, d) for d in ("best", "ckpts", "eval_logs"))
for d in (best_dir, ckpt_dir, eval_dir):
    os.makedirs(d, exist_ok=True)
with open(os.path.join(save_dir, "args.json"), "w") as f:
    json.dump({"start_from": model_zip, "steps": steps, "seed": seed,
               "env": {k: v for k, v in os.environ.items() if k.startswith("TWIST")}}, f, indent=2)

train_env, eval_env = P.build_train_eval_envs_full(twist.ENV_ID, seed=seed)
with open(vec_pkl, "rb") as f:
    old = pickle.load(f)
train_env.obs_rms = copy.deepcopy(old.obs_rms)
eval_env.obs_rms = copy.deepcopy(old.obs_rms)
model = SAC.load(model_zip, env=train_env, device="cpu", learning_starts=2000,
                 tensorboard_log=os.path.join(save_dir, "tb_logs"))
callbacks = [
    EvalCallback(eval_env, best_model_save_path=best_dir, log_path=eval_dir, eval_freq=10_000,
                 n_eval_episodes=30, deterministic=True, render=False),
    CheckpointCallback(save_freq=50_000, save_path=ckpt_dir, name_prefix="sac_her_hand",
                       save_replay_buffer=False, save_vecnormalize=True),
    P.SaveVecNormalizeOnBest(best_dir=best_dir, train_env=train_env, eval_env=eval_env, verbose=1),
    P.TimeLoggingCallback(log_every_steps=10_000),
]
model.learn(total_timesteps=steps, callback=callbacks)
print("Best model :", os.path.join(best_dir, "best_model.zip"))