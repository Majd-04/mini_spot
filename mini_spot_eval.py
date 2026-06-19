import argparse
import os
import pickle

import torch
from rsl_rl.runners import OnPolicyRunner

import genesis as gs

from mini_spot_env import MINI_SPOT_ENV


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="mini_spot_walking")
    parser.add_argument("--ckpt", type=int, default=100)
    args = parser.parse_args()

    gs.init(backend=gs.cpu)

    log_dir = f"logs/{args.exp_name}"
    with open(f"logs/{args.exp_name}/cfgs.pkl", "rb") as f:
        env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = pickle.load(f)
    reward_cfg["reward_scales"] = {}

    env = MINI_SPOT_ENV(
        num_envs=1,
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        command_cfg=command_cfg,
        show_viewer=True,
    )

    runner = OnPolicyRunner(env, train_cfg, log_dir, device=gs.device)
    runner.load(os.path.join(log_dir, f"model_{args.ckpt}.pt"))
    policy = runner.get_inference_policy(device=gs.device)

    # Export policy network to ONNX format
    print("Exporting policy checkpoint to ONNX...")
    runner.export_policy_to_onnx(path=log_dir, filename="policy.onnx")
    print(f"Exported policy successfully to {log_dir}/policy.onnx")

    obs_dict = env.reset()
    with torch.no_grad():
        while True:
            print("\n================ Observation (Policy Input) ================")
            print(obs_dict["policy"])
            
            actions = policy(obs_dict)
            
            print("================ Action (Network Output) ================")
            print(actions)
            
            obs_dict, rews, dones, infos = env.step(actions)
            policy.reset(dones)


if __name__ == "__main__":
    main()

"""
# evaluation
python mini_spot_eval.py -e mini_spot_walking --ckpt 100
"""
