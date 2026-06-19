import argparse
import os
import pickle
import shutil

from rsl_rl.runners import OnPolicyRunner
import genesis as gs
from mini_spot_env import MINI_SPOT_ENV


def get_train_cfg(exp_name):
    train_cfg_dict = {
        "algorithm": {
            "class_name": "PPO",
            "clip_param": 0.2,
            "desired_kl": 0.01,
            "entropy_coef": 0.01,
            "gamma": 0.99,
            "lam": 0.95,
            "learning_rate": 0.001,
            "max_grad_norm": 1.0,
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "schedule": "adaptive",
            "use_clipped_value_loss": True,
            "value_loss_coef": 1.0,
        },
        "actor": {
            "class_name": "RNNModel",
            "hidden_dims": [512, 256, 128],
            "activation": "elu",
            "distribution_cfg": {
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                "std_type": "scalar",
            },
            "rnn_type": "lstm",
            "rnn_hidden_dim": 256,
            "rnn_num_layers": 1,
        },
        "critic": {
            "class_name": "RNNModel",
            "hidden_dims": [512, 256, 128],
            "activation": "elu",
            "rnn_type": "lstm",
            "rnn_hidden_dim": 256,
            "rnn_num_layers": 1,
        },
        "obs_groups": {
            "actor": ["policy"],
            "critic": ["critic"],
        },
        "num_steps_per_env": 24,
        "save_interval": 100,
        "run_name": exp_name,
        "logger": "tensorboard",
    }

    return train_cfg_dict


def get_cfgs():
    env_cfg = {
        "num_actions": 12,
        "default_joint_angles": {  # [rad]
            "motor_front_left_shoulder": 0.0,
            "motor_front_right_shoulder": 0.0,
            "motor_rear_left_shoulder": 0.0,
            "motor_rear_right_shoulder": 0.0,
            
            # Thighs pitched backwards (within the [-0.97, 2.17] URDF limits)
            "motor_front_left_leg": 0.658319,    
            "motor_front_right_leg": 0.658319,
            "motor_rear_left_leg": 0.658319,
            "motor_rear_right_leg": 0.658319,
            
            # Knees bent forwards (within the [-2.59, 0.1] URDF limits)
            "foot_motor_front_left": -1.0472,    
            "foot_motor_front_right": -1.0472,
            "foot_motor_rear_left": -1.0472,
            "foot_motor_rear_right": -1.0472,
        },
    
        "joint_names":  ['motor_front_left_shoulder',
                        'motor_front_right_shoulder',
                        'motor_rear_left_shoulder',
                        'motor_rear_right_shoulder',
                        'motor_front_left_leg' ,
                        'motor_front_right_leg' ,
                        'motor_rear_left_leg' ,
                        'motor_rear_right_leg' ,
                        'foot_motor_front_left' ,
                        'foot_motor_front_right' ,
                        'foot_motor_rear_left',
                        'foot_motor_rear_right'],

        # PD
        "kp": 500.0,
        "kd": 5.0,
        # termination
        "termination_if_roll_greater_than": 10,  # degree
        "termination_if_pitch_greater_than": 10,
        # base pose
        "base_init_pos": [0.0, 0.0, 0.21],
        "base_init_quat": [1.0, 0.0, 0.0, 0.0],
        "episode_length_s": 20.0,
        "resampling_time_s": 4.0,
        "action_scale": 0.25,
        "simulate_action_latency": True,
        "clip_actions": 100.0,
    }
    obs_cfg = {
        "obs_scales": {
            "lin_vel": 2.0,
            "ang_vel": 0.25,
            "dof_pos": 1.0,
            "dof_vel": 0.05,
        },
    }
    reward_cfg = {
        "tracking_sigma": 0.25,
        "base_height_target": 0.3,
        "feet_height_target": 0.075,
        "reward_scales": {
            "tracking_lin_vel": 1.0,
            "tracking_ang_vel": 0.2,
            "lin_vel_z": -1.0,
            "base_height": -50.0,
            "action_rate": -0.005,
            "similar_to_default": -0.1,
        },
    }
    command_cfg = {
        "num_commands": 3,
        "lin_vel_x_range": [-0.5, 0.5],
        "lin_vel_y_range": [-0.5, 0.5],
        "ang_vel_range": [-0.5, 0.5],
    }

    return env_cfg, obs_cfg, reward_cfg, command_cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="mini_spot_walking")
    parser.add_argument("-B", "--num_envs", type=int, default=4096)
    parser.add_argument("--max_iterations", type=int, default=101)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    log_dir = f"logs/{args.exp_name}"
    env_cfg, obs_cfg, reward_cfg, command_cfg = get_cfgs()
    train_cfg = get_train_cfg(args.exp_name)

    if os.path.exists(log_dir):
        shutil.rmtree(log_dir)
    os.makedirs(log_dir, exist_ok=True)

    with open(f"{log_dir}/cfgs.pkl", "wb") as f:
        pickle.dump([env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg], f)

    gs.init(backend=gs.gpu, precision="32", logging_level="warning", seed=args.seed, performance_mode=True)

    env = MINI_SPOT_ENV(
        num_envs=args.num_envs, env_cfg=env_cfg, obs_cfg=obs_cfg, reward_cfg=reward_cfg, command_cfg=command_cfg
    )

    runner = OnPolicyRunner(env, train_cfg, log_dir, device=gs.device)

    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)

    # Export policy network to ONNX format
    print("Exporting trained policy to ONNX...")
    runner.export_policy_to_onnx(path=log_dir, filename="policy.onnx")
    print(f"Exported policy successfully to {log_dir}/policy.onnx")


if __name__ == "__main__":
    main()

"""
# training
python mini_spot_train.py
"""
