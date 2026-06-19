import math
from typing import Optional

import torch
from tensordict import TensorDict

import genesis as gs
from genesis.utils.geom import quat_to_xyz, transform_by_quat, inv_quat, transform_quat_by_quat


def gs_rand(lower, upper, batch_shape):
    assert lower.shape == upper.shape
    return (upper - lower) * torch.rand(size=(*batch_shape, *lower.shape), dtype=gs.tc_float, device=gs.device) + lower


class MINI_SPOT_ENV:
    def __init__(self, num_envs, env_cfg, obs_cfg, reward_cfg, command_cfg, show_viewer=False):
        self.num_envs: int = num_envs
        self.num_actions = env_cfg["num_actions"]
        self.cfg = env_cfg
        self.num_commands = command_cfg["num_commands"]
        self.device = gs.device

        self.simulate_action_latency = True  # there is a 1 step latency on real robot
        self.dt = 0.02  # control frequency on real robot is 50hz
        self.max_episode_length = math.ceil(env_cfg["episode_length_s"] / self.dt)

        self.env_cfg = env_cfg
        self.obs_cfg = obs_cfg
        self.reward_cfg = reward_cfg
        self.command_cfg = command_cfg

        self.obs_scales: dict[str, float] = obs_cfg["obs_scales"]
        self.reward_scales: dict[str, float] = reward_cfg["reward_scales"]

        # create scene
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                dt=self.dt,
                substeps=2,
            ),
            rigid_options=gs.options.RigidOptions(
                enable_self_collision=False,
                tolerance=1e-5,
                # For this locomotion policy, there are usually no more than 20 collision pairs. Setting a low value
                # can save memory. Violating this condition will raise an exception.
                max_collision_pairs=20,
            ),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(2.0, 0.0, 2.5),
                camera_lookat=(0.0, 0.0, 0.5),
                camera_fov=40,
                refresh_rate=int(1.0 / self.dt),
            ),
            vis_options=gs.options.VisOptions(rendered_envs_idx=[0]),
            show_viewer=show_viewer,
        )

        # add plain
        self.scene.add_entity(
            gs.morphs.URDF(
                file="urdf/plane/plane.urdf",
                fixed=True,
            )
        )

        # add robot
        self.robot = self.scene.add_entity(
            gs.morphs.URDF(
                file="/home/majd/Genesis/mini_spot/rex/rex.urdf",
                pos=self.env_cfg["base_init_pos"],
                quat=self.env_cfg["base_init_quat"],
            ),
        )

        # add IMU sensor
        self.imu = self.scene.add_sensor(
            gs.sensors.IMU(
                entity_idx=self.robot.idx,
                link_idx_local=0,
            )
        )

        # build
        self.scene.build(n_envs=num_envs)

        # names to indices
        self.motors_dof_idx = torch.tensor(
            [self.robot.get_joint(name).dof_start for name in self.env_cfg["joint_names"]],
            dtype=gs.tc_int,
            device=gs.device,
        )
        self.actions_dof_idx = torch.argsort(self.motors_dof_idx)

        # simulate servo motors with position control and PD gains
        # self.robot.set_dofs_damping(1000.0 , self.motors_dof_idx)  # high damping to make the robot more responsive to actions
        # self.robot.set_dofs_stiffness(10.0 , self.motors_dof_idx)
        # PD control parameters
        self.robot.set_dofs_kp([self.env_cfg["kp"]] * self.num_actions, self.motors_dof_idx)
        self.robot.set_dofs_kv([self.env_cfg["kd"]] * self.num_actions, self.motors_dof_idx)

        # Define global gravity direction vector
        self.global_gravity = torch.tensor([0.0, 0.0, -1.0], dtype=gs.tc_float, device=gs.device)

        # Initial state
        self.init_base_pos = torch.tensor(self.env_cfg["base_init_pos"], dtype=gs.tc_float, device=gs.device)
        self.init_base_quat = torch.tensor(self.env_cfg["base_init_quat"], dtype=gs.tc_float, device=gs.device)
        self.inv_base_init_quat = inv_quat(self.init_base_quat)
        self.init_dof_pos = torch.tensor(
            [self.env_cfg["default_joint_angles"][joint.name] for joint in self.robot.joints[1:]],
            dtype=gs.tc_float,
            device=gs.device,
        )
        self.init_qpos = torch.concatenate((self.init_base_pos, self.init_base_quat, self.init_dof_pos))
        self.init_projected_gravity = transform_by_quat(self.global_gravity, self.inv_base_init_quat)

        # initialize buffers
        self.base_lin_vel = torch.empty((self.num_envs, 3), dtype=gs.tc_float, device=gs.device)
        self.base_ang_vel = torch.empty((self.num_envs, 3), dtype=gs.tc_float, device=gs.device)
        self.projected_gravity = torch.empty((self.num_envs, 3), dtype=gs.tc_float, device=gs.device)
        self.rew_buf = torch.empty((self.num_envs,), dtype=gs.tc_float, device=gs.device)
        self.reset_buf = torch.ones((self.num_envs,), dtype=gs.tc_bool, device=gs.device)
        self.episode_length_buf = torch.empty((self.num_envs,), dtype=gs.tc_int, device=gs.device)
        # Initialize UniformVelocityCommand generator
        self.command_generator = UniformVelocityCommand(
            num_envs=self.num_envs,
            device=self.device,
            robot_entity=self.robot,
            lin_vel_x_range=self.command_cfg.get("lin_vel_x_range", (-0.5, 0.5)),
            lin_vel_y_range=self.command_cfg.get("lin_vel_y_range", (-0.5, 0.5)),
            ang_vel_z_range=self.command_cfg.get("ang_vel_range") or self.command_cfg.get("ang_vel_z_range") or (-1.0, 1.0),
            heading_range=self.command_cfg.get("heading_range", None),
            heading_command=self.command_cfg.get("heading_command", False),
            rel_heading_envs=self.command_cfg.get("rel_heading_envs", 0.5),
            rel_standing_envs=self.command_cfg.get("rel_standing_envs", 0.1),
            heading_control_stiffness=self.command_cfg.get("heading_control_stiffness", 1.0),
            resampling_time_range=self.command_cfg.get("resampling_time_range", (2.0, 5.0)),
        )
        self.commands = self.command_generator.command
        self.commands_scale = torch.tensor(
            [self.obs_scales["lin_vel"], self.obs_scales["lin_vel"], self.obs_scales["ang_vel"]],
            device=gs.device,
            dtype=gs.tc_float,
        )
        self.actions = torch.zeros((self.num_envs, self.num_actions), dtype=gs.tc_float, device=gs.device)
        self.last_actions = torch.zeros_like(self.actions)
        self.last_last_actions = torch.zeros_like(self.actions)
        self.dof_pos = torch.empty_like(self.actions)
        self.dof_vel = torch.empty_like(self.actions)
        self.last_dof_vel = torch.zeros_like(self.actions)
        self.base_pos = torch.empty((self.num_envs, 3), dtype=gs.tc_float, device=gs.device)
        self.base_quat = torch.empty((self.num_envs, 4), dtype=gs.tc_float, device=gs.device)
        self.base_euler = torch.empty((self.num_envs, 3), dtype=gs.tc_float, device=gs.device)
        self.default_dof_pos = torch.tensor(
            [self.env_cfg["default_joint_angles"][name] for name in self.env_cfg["joint_names"]],
            dtype=gs.tc_float,
            device=gs.device,
        )
        self.extras = dict()  # extra information for logging

        # prepare reward functions and multiply reward scales by dt
        self.reward_functions, self.episode_sums = dict(), dict()
        for name in self.reward_scales.keys():
            self.reward_scales[name] *= self.dt
            self.reward_functions[name] = getattr(self, "_reward_" + name)
            self.episode_sums[name] = torch.zeros((self.num_envs,), dtype=gs.tc_float, device=gs.device)

        self.reset()

    def step(self, actions):
        self.actions = torch.clip(actions, -self.env_cfg["clip_actions"], self.env_cfg["clip_actions"])
        exec_actions = self.last_actions if self.simulate_action_latency else self.actions
        target_dof_pos = exec_actions * self.env_cfg["action_scale"] + self.default_dof_pos
        self.robot.control_dofs_position(target_dof_pos[:, self.actions_dof_idx], slice(6, 18))
        self.scene.step()

        # update buffers
        self.episode_length_buf += 1
        self.base_pos = self.robot.get_pos()
        self.base_quat = self.robot.get_quat()
        self.base_euler = quat_to_xyz(
            transform_quat_by_quat(self.inv_base_init_quat, self.base_quat), rpy=True, degrees=True
        )
        inv_base_quat = inv_quat(self.base_quat)
        self.base_lin_vel = transform_by_quat(self.robot.get_vel(), inv_base_quat)
        self.base_ang_vel = transform_by_quat(self.robot.get_ang(), inv_base_quat)
        self.projected_gravity = transform_by_quat(self.global_gravity, inv_base_quat)
        self.dof_pos = self.robot.get_dofs_position(self.motors_dof_idx)
        self.dof_vel = self.robot.get_dofs_velocity(self.motors_dof_idx)

        # compute reward
        self.rew_buf.zero_()
        for name, reward_func in self.reward_functions.items():
            rew = reward_func() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew

        # update command generator
        self.command_generator.update(self.dt)

        # check termination and reset
        self.reset_buf = self.episode_length_buf > self.max_episode_length
        self.reset_buf |= torch.abs(self.base_euler[:, 1]) > self.env_cfg["termination_if_pitch_greater_than"]
        self.reset_buf |= torch.abs(self.base_euler[:, 0]) > self.env_cfg["termination_if_roll_greater_than"]
        self.reset_buf |= self.scene.rigid_solver.get_error_envs_mask()

        # Compute timeout
        self.extras["time_outs"] = (self.episode_length_buf > self.max_episode_length).to(dtype=gs.tc_float)

        # Reset environment if necessary
        self._reset_idx(self.reset_buf)

        # update observations
        self._update_observation()

        self.last_last_actions.copy_(self.last_actions)
        self.last_actions.copy_(self.actions)
        self.last_dof_vel.copy_(self.dof_vel)

        return self.get_observations(), self.rew_buf, self.reset_buf, self.extras

    def get_observations(self):
        return TensorDict(
            {
                "policy": self.obs_buf,
                "critic": self.critic_obs_buf,
            },
            batch_size=[self.num_envs],
        )

    def _reset_idx(self, envs_idx=None):
        # reset state
        self.robot.set_qpos(self.init_qpos, envs_idx=envs_idx, zero_velocity=True, skip_forward=True)

        # reset buffers
        if envs_idx is None:
            self.base_pos.copy_(self.init_base_pos)
            self.base_quat.copy_(self.init_base_quat)
            self.projected_gravity.copy_(self.init_projected_gravity)
            self.dof_pos.copy_(self.init_dof_pos)
            self.base_lin_vel.zero_()
            self.base_ang_vel.zero_()
            self.dof_vel.zero_()
            self.actions.zero_()
            self.last_actions.zero_()
            self.last_last_actions.zero_()
            self.last_dof_vel.zero_()
            self.episode_length_buf.zero_()
            self.reset_buf.fill_(True)
        else:
            torch.where(envs_idx[:, None], self.init_base_pos, self.base_pos, out=self.base_pos)
            torch.where(envs_idx[:, None], self.init_base_quat, self.base_quat, out=self.base_quat)
            torch.where(
                envs_idx[:, None], self.init_projected_gravity, self.projected_gravity, out=self.projected_gravity
            )
            torch.where(envs_idx[:, None], self.init_dof_pos, self.dof_pos, out=self.dof_pos)
            self.base_lin_vel.masked_fill_(envs_idx[:, None], 0.0)
            self.base_ang_vel.masked_fill_(envs_idx[:, None], 0.0)
            self.dof_vel.masked_fill_(envs_idx[:, None], 0.0)
            self.actions.masked_fill_(envs_idx[:, None], 0.0)
            self.last_actions.masked_fill_(envs_idx[:, None], 0.0)
            self.last_last_actions.masked_fill_(envs_idx[:, None], 0.0)
            self.last_dof_vel.masked_fill_(envs_idx[:, None], 0.0)
            self.episode_length_buf.masked_fill_(envs_idx, 0)
            self.reset_buf.masked_fill_(envs_idx, True)

        # fill extras
        n_envs = envs_idx.sum() if envs_idx is not None else self.num_envs
        self.extras["episode"] = {}
        for key, value in self.episode_sums.items():
            if envs_idx is None:
                mean = value.mean()
            else:
                mean = torch.where(n_envs > 0, value[envs_idx].sum() / n_envs, 0.0)
            self.extras["episode"]["rew_" + key] = mean / self.env_cfg["episode_length_s"]
            if envs_idx is None:
                value.zero_()
            else:
                value.masked_fill_(envs_idx, 0.0)

        # reset command generator for the reset environments
        if envs_idx is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        else:
            env_ids = envs_idx.nonzero(as_tuple=False).flatten()
        self.command_generator.reset_envs(env_ids)

    def _update_observation(self):
        # Read the IMU sensor measurements
        imu_data = self.imu.read()

        # Update angular velocity from the IMU
        self.base_ang_vel = imu_data.ang_vel

        # Estimate projected gravity from the IMU accelerometer reading (divided by 9.81 and negated).
        # On reset, before any simulator step, the IMU accelerometer reading is zero.
        # We fallback to the true projected gravity using base_quat in this case.
        inv_base_quat = inv_quat(self.base_quat)
        true_gravity = transform_by_quat(self.global_gravity, inv_base_quat)
        self.projected_gravity = - imu_data.lin_acc / 9.81
        
        is_zero = (torch.norm(imu_data.lin_acc, dim=-1) < 1e-3)
        self.projected_gravity = torch.where(is_zero[:, None], true_gravity, self.projected_gravity)

        self.obs_buf = torch.concatenate(
            (
                self.base_ang_vel * self.obs_scales["ang_vel"],       # omega_base: 3
                self.projected_gravity,                                # g: 3
                self.commands * self.commands_scale,                  # v_cmd: 3
                self.actions,                                          # a_{t-1}: 12
                self.last_actions,                                     # a_{t-2}: 12
                self.last_last_actions,                                # a_{t-3}: 12
                # self.base_ang_vel * self.obs_scales["ang_vel"],  # 3
                # self.projected_gravity,  # 3
                # self.commands * self.commands_scale,  # 3
                # (self.dof_pos - self.default_dof_pos) * self.obs_scales["dof_pos"],  # 12
                # self.dof_vel * self.obs_scales["dof_vel"],  # 12
                # self.actions,  # 12
            ),
            dim=-1,
        )

        self.critic_obs_buf = torch.concatenate(
            (
                self.base_ang_vel * self.obs_scales["ang_vel"],  # 3
                self.projected_gravity,  # 3
                self.commands * self.commands_scale,  # 3
                (self.dof_pos - self.default_dof_pos) * self.obs_scales["dof_pos"],  # 12
                self.dof_vel * self.obs_scales["dof_vel"],  # 12
                self.actions,  # 12
            ),
            dim=-1,
        )

    def reset(self):
        self._reset_idx()
        self._update_observation()
        return self.get_observations()

    # ------------ reward functions----------------
    def _reward_tracking_lin_vel(self):
        # Tracking of linear velocity commands (xy axes)
        lin_vel_error = torch.sum(torch.square(self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
        return torch.exp(-lin_vel_error / self.reward_cfg["tracking_sigma"])

    def _reward_tracking_ang_vel(self):
        # Tracking of angular velocity commands (yaw)
        ang_vel_error = torch.square(self.commands[:, 2] - self.base_ang_vel[:, 2])
        return torch.exp(-ang_vel_error / self.reward_cfg["tracking_sigma"])

    def _reward_lin_vel_z(self):
        # Penalize z axis base linear velocity
        return torch.square(self.base_lin_vel[:, 2])

    def _reward_action_rate(self):
        # Penalize changes in actions
        return torch.sum(torch.square(self.last_actions - self.actions), dim=1)

    def _reward_similar_to_default(self):
        # Penalize joint poses far away from default pose
        return torch.sum(torch.abs(self.dof_pos - self.default_dof_pos), dim=1)

    def _reward_base_height(self):
        # Penalize base height away from target
        return torch.square(self.base_pos[:, 2] - self.reward_cfg["base_height_target"])


class UniformVelocityCommand:  
    r"""Command generator that generates a velocity command in SE(2) from uniform distribution.  
      
    The command comprises of a linear velocity in x and y direction and an angular velocity around  
    the z-axis. It is given in the robot's base frame.  
      
    If the heading_command flag is set to True, the angular velocity is computed from the heading  
    error similar to doing a proportional control on the heading error. The target heading is sampled   
    uniformly from the provided range. Otherwise, the angular velocity is sampled uniformly from the   
    provided range.  
    """  
  
    def __init__(  
        self,  
        num_envs: int,  
        device: torch.device,  
        robot_entity,  
        lin_vel_x_range: tuple = (-0.5, 0.5),  
        lin_vel_y_range: tuple = (-0.5, 0.5),  
        ang_vel_z_range: tuple = (-1.0, 1.0),  
        heading_range: Optional[tuple] = None,  
        heading_command: bool = False,  
        rel_heading_envs: float = 0.5,  
        rel_standing_envs: float = 0.1,  
        heading_control_stiffness: float = 1.0,  
        resampling_time_range: tuple = (2.0, 5.0),  
    ):  
        """Initialize the command generator.  
          
        Args:  
            num_envs: Number of parallel environments  
            device: Torch device for computations  
            robot_entity: The RigidEntity to control  
            lin_vel_x_range: Range for linear velocity in x direction  
            lin_vel_y_range: Range for linear velocity in y direction    
            ang_vel_z_range: Range for angular velocity around z axis  
            heading_range: Range for heading targets (if heading_command=True)  
            heading_command: Whether to use heading-based angular velocity control  
            rel_heading_envs: Probability of using heading control per environment  
            rel_standing_envs: Probability of standing (zero velocity) per environment  
            heading_control_stiffness: Proportional gain for heading control  
            resampling_time_range: Range for command resampling time  
        """  
        self.num_envs = num_envs  
        self.device = device  
        self.robot = robot_entity  
          
        # Configuration  
        self.lin_vel_x_range = lin_vel_x_range  
        self.lin_vel_y_range = lin_vel_y_range  
        self.ang_vel_z_range = ang_vel_z_range  
        self.heading_range = heading_range  
        self.heading_command = heading_command  
        self.rel_heading_envs = rel_heading_envs  
        self.rel_standing_envs = rel_standing_envs  
        self.heading_control_stiffness = heading_control_stiffness  
        self.resampling_time_range = resampling_time_range  
          
        # Validate configuration  
        if self.heading_command and self.heading_range is None:  
            raise ValueError(  
                "The velocity command has heading commands active (heading_command=True) but the "  
                "'heading_range' parameter is set to None."  
            )  
        if self.heading_range and not self.heading_command:  
            print(  
                f"Warning: The velocity command has the 'heading_range' attribute set to "  
                f"'{self.heading_range}' but the heading command is not active. Consider setting "  
                f"heading_command=True."  
            )  
          
        # Create buffers to store the command  
        # -- command: x vel, y vel, yaw vel  
        self.vel_command_b = torch.zeros(self.num_envs, 3, device=self.device)  
        self.heading_target = torch.zeros(self.num_envs, device=self.device)  
        self.is_heading_env = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)  
        self.is_standing_env = torch.zeros_like(self.is_heading_env)  
          
        # -- metrics  
        self.metrics = {  
            "error_vel_xy": torch.zeros(self.num_envs, device=self.device),  
            "error_vel_yaw": torch.zeros(self.num_envs, device=self.device),  
        }  
          
        # Resampling timers  
        self.command_timer = torch.zeros(self.num_envs, device=self.device)  
        self.resample_time = torch.zeros(self.num_envs, device=self.device)  
          
        # Initialize commands  
        self._resample_command(torch.arange(self.num_envs, device=self.device))  
  
    @property  
    def command(self) -> torch.Tensor:  
        """The desired base velocity command in the base frame. Shape is (num_envs, 3)."""  
        return self.vel_command_b  
  
    def update(self, dt: float):  
        """Update the command generator.  
          
        Args:  
            dt: Time step since last update  
        """  
        # Update timers  
        self.command_timer += dt  
          
        # Check which environments need resampling  
        env_ids = (self.command_timer >= self.resample_time).nonzero(as_tuple=False).flatten()  
        if len(env_ids) > 0:  
            self._resample_command(env_ids)  
            self.command_timer[env_ids] = 0.0  
            self.resample_time[env_ids] = torch.empty(  
                len(env_ids), device=self.device  
            ).uniform_(*self.resampling_time_range)  
          
        # Update command based on heading/standing modes  
        self._update_command()  
          
        # Update metrics  
        self._update_metrics(dt)  
  
    def _resample_command(self, env_ids: torch.Tensor):  
        """Resample velocity commands for specified environments."""  
        if len(env_ids) == 0:  
            return  
              
        # Sample velocity commands  
        r = torch.empty(len(env_ids), device=self.device)  
        # -- linear velocity - x direction  
        self.vel_command_b[env_ids, 0] = r.uniform_(*self.lin_vel_x_range)  
        # -- linear velocity - y direction    
        self.vel_command_b[env_ids, 1] = r.uniform_(*self.lin_vel_y_range)  
        # -- angular velocity - rotation around z  
        self.vel_command_b[env_ids, 2] = r.uniform_(*self.ang_vel_z_range)  
          
        # Heading target  
        if self.heading_command:  
            self.heading_target[env_ids] = r.uniform_(*self.heading_range)  
            # Update heading envs  
            self.is_heading_env[env_ids] = r.uniform_(0.0, 1.0) <= self.rel_heading_envs  
          
        # Update standing envs  
        self.is_standing_env[env_ids] = r.uniform_(0.0, 1.0) <= self.rel_standing_envs  
  
    def _update_command(self):  
        """Post-process the velocity command.  
          
        This function sets velocity command to zero for standing environments and computes angular  
        velocity from heading direction if the heading_command flag is set.  
        """  
        # Compute angular velocity from heading direction  
        if self.heading_command:  
            # Resolve indices of heading envs  
            env_ids = self.is_heading_env.nonzero(as_tuple=False).flatten()  
            if len(env_ids) > 0:  
                # Get current heading from robot orientation  
                current_quat = self.robot.get_quat(envs_idx=env_ids)  
                # Convert quaternion to yaw angle  
                current_heading = self._quat_to_yaw(current_quat)  
                  
                # Compute heading error  
                heading_error = self._wrap_to_pi(self.heading_target[env_ids] - current_heading)  
                  
                # Compute angular velocity using proportional control  
                self.vel_command_b[env_ids, 2] = torch.clip(  
                    self.heading_control_stiffness * heading_error,  
                    min=self.ang_vel_z_range[0],  
                    max=self.ang_vel_z_range[1],  
                )  
          
        # Enforce standing (i.e., zero velocity command) for standing envs  
        standing_env_ids = self.is_standing_env.nonzero(as_tuple=False).flatten()  
        if len(standing_env_ids) > 0:  
            self.vel_command_b[standing_env_ids, :] = 0.0  
  
    def _update_metrics(self, dt: float):  
        """Update velocity tracking metrics."""  
        # Get current robot velocities  
        current_vel = self.robot.get_vel()  # Shape: (num_envs, 3)  
        current_ang = self.robot.get_ang()  # Shape: (num_envs, 3)  
          
        # Compute errors  
        vel_xy_error = torch.norm(self.vel_command_b[:, :2] - current_vel[:, :2], dim=-1)  
        vel_yaw_error = torch.abs(self.vel_command_b[:, 2] - current_ang[:, 2])  
          
        # Accumulate metrics  
        self.metrics["error_vel_xy"] += vel_xy_error * dt  
        self.metrics["error_vel_yaw"] += vel_yaw_error * dt  
  
    def _quat_to_yaw(self, quat: torch.Tensor) -> torch.Tensor:  
        """Convert quaternion to yaw angle.  
          
        Args:  
            quat: Quaternion tensor of shape (N, 4) in (w, x, y, z) format  
              
        Returns:  
            Yaw angle in radians  
        """  
        # Genesis uses (w, x, y, z) quaternion format  
        w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]  
        yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))  
        return yaw  
  
    def _wrap_to_pi(self, angles: torch.Tensor) -> torch.Tensor:  
        """Wrap angles to [-pi, pi] range."""  
        return (angles + torch.pi) % (2 * torch.pi) - torch.pi  
  
    def reset_metrics(self):  
        """Reset all metrics to zero."""  
        self.metrics["error_vel_xy"] = torch.zeros(self.num_envs, device=self.device)  
        self.metrics["error_vel_yaw"] = torch.zeros(self.num_envs, device=self.device)

    def reset_envs(self, env_ids: torch.Tensor):
        """Reset command generator state for specific environment IDs."""
        if len(env_ids) == 0:
            return
        self._resample_command(env_ids)
        self.command_timer[env_ids] = 0.0
        self.resample_time[env_ids] = torch.empty(
            len(env_ids), device=self.device
        ).uniform_(*self.resampling_time_range)
        self.metrics["error_vel_xy"][env_ids] = 0.0
        self.metrics["error_vel_yaw"][env_ids] = 0.0

