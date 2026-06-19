import argparse
import os
import pickle
import threading
import time
import math
import tkinter as tk
from tkinter import ttk
import torch
from rsl_rl.runners import OnPolicyRunner
import genesis as gs
from mini_spot_env import MINI_SPOT_ENV

class JoystickGUI(threading.Thread):
    def __init__(self):
        super().__init__()
        self.daemon = True
        
        self.lock = threading.Lock()
        self.lin_vel_x = 0.0
        self.lin_vel_y = 0.0
        self.ang_vel = 0.0
        
        self.max_lin_vel_x = 0.5
        self.max_lin_vel_y = 0.5
        self.max_ang_vel = 0.5
        
        self.running = True
        self.is_dragging = False
        
        self.keys_pressed = {
            'w': False,
            's': False,
            'a': False,
            'd': False,
            'q': False,
            'e': False,
        }

    def run(self):
        self.root = tk.Tk()
        self.root.title("MINI SPOT Joystick Controller")
        self.root.geometry("400x580")
        self.root.configure(bg="#121212")
        self.root.resizable(False, False)

        # Style configurations
        self.style = ttk.Style()
        self.style.theme_use("default")
        self.style.configure("TProgressbar", thickness=8, troughcolor="#1E1E1E", color="#00B0FF")

        # Header Title
        title_label = tk.Label(
            self.root,
            text="MINI SPOT CONTROLLER",
            font=("Helvetica", 18, "bold"),
            bg="#121212",
            fg="#00B0FF",
            pady=15
        )
        title_label.pack()

        # Canvas for Joystick
        self.canvas_size = 220
        self.center = self.canvas_size // 2
        self.joy_radius = 80
        self.knob_radius = 20

        self.canvas_frame = tk.Frame(self.root, bg="#121212")
        self.canvas_frame.pack(pady=10)

        self.canvas = tk.Canvas(
            self.canvas_frame,
            width=self.canvas_size,
            height=self.canvas_size,
            bg="#1E1E1E",
            bd=0,
            highlightthickness=2,
            highlightbackground="#333333",
            highlightcolor="#00B0FF"
        )
        self.canvas.pack()

        # Draw Joystick Visual elements
        # Outer boundary circle
        self.canvas.create_oval(
            self.center - self.joy_radius,
            self.center - self.joy_radius,
            self.center + self.joy_radius,
            self.center + self.joy_radius,
            outline="#424242",
            width=2,
            dash=(4, 4)
        )
        # Center target crosshair lines
        self.canvas.create_line(self.center - 10, self.center, self.center + 10, self.center, fill="#424242", width=1)
        self.canvas.create_line(self.center, self.center - 10, self.center, self.center + 10, fill="#424242", width=1)

        # Joystick Knob
        self.knob = self.canvas.create_oval(
            self.center - self.knob_radius,
            self.center - self.knob_radius,
            self.center + self.knob_radius,
            self.center + self.knob_radius,
            fill="#00B0FF",
            outline="#FFFFFF",
            width=1
        )

        # Bind Mouse Events to Canvas
        self.canvas.bind("<Button-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)

        # Bind Keyboard Events to Root
        self.root.bind("<KeyPress>", self.on_key_press)
        self.root.bind("<KeyRelease>", self.on_key_release)
        self.root.bind("<space>", self.emergency_stop)

        # Readout Panel
        readout_frame = tk.Frame(self.root, bg="#1E1E1E", bd=1, relief=tk.FLAT, padx=15, pady=10)
        readout_frame.pack(fill=tk.X, padx=30, pady=10)

        # Sub-grid for readouts
        self.lbl_x = tk.Label(readout_frame, text="Forward (X):  0.00 m/s", font=("Helvetica", 11), bg="#1E1E1E", fg="#E0E0E0")
        self.lbl_x.grid(row=0, column=0, sticky="w", pady=3)

        self.lbl_y = tk.Label(readout_frame, text="Lateral (Y):  0.00 m/s", font=("Helvetica", 11), bg="#1E1E1E", fg="#E0E0E0")
        self.lbl_y.grid(row=1, column=0, sticky="w", pady=3)

        self.lbl_yaw = tk.Label(readout_frame, text="Rotation (Z): 0.00 rad/s", font=("Helvetica", 11), bg="#1E1E1E", fg="#E0E0E0")
        self.lbl_yaw.grid(row=2, column=0, sticky="w", pady=3)

        # Instruction Cards
        instruction_frame = tk.Frame(self.root, bg="#121212")
        instruction_frame.pack(pady=10)

        instructions = (
            "Keyboard: W/S (Fwd/Bwd)  |  A/D (Left/Right)\n"
            "          Q/E (Turn L/R) |  Space (Stop)\n"
            "Mouse   : Drag Blue Joystick Knob"
        )
        lbl_instr = tk.Label(
            instruction_frame,
            text=instructions,
            font=("Courier", 9),
            bg="#121212",
            fg="#888888",
            justify=tk.LEFT
        )
        lbl_instr.pack()

        # Handle window closure
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.running = True
        self.update_loop()
        self.root.mainloop()

    def on_press(self, event):
        self.is_dragging = True
        self.process_joystick_input(event.x, event.y)

    def on_drag(self, event):
        if self.is_dragging:
            self.process_joystick_input(event.x, event.y)

    def on_release(self, event):
        self.is_dragging = False
        with self.lock:
            self.lin_vel_x = 0.0
            self.lin_vel_y = 0.0
        self.reset_knob_visuals()

    def process_joystick_input(self, mx, my):
        dx = mx - self.center
        dy = my - self.center
        dist = math.sqrt(dx**2 + dy**2)

        if dist > self.joy_radius:
            dx = (dx / dist) * self.joy_radius
            dy = (dy / dist) * self.joy_radius
            dist = self.joy_radius

        # Draw knob at active drag position
        self.canvas.coords(
            self.knob,
            self.center + dx - self.knob_radius,
            self.center + dy - self.knob_radius,
            self.center + dx + self.knob_radius,
            self.center + dy + self.knob_radius
        )

        # Map to velocity coordinates (standard robotics REP-103: Up is +X, Left is +Y)
        # Note: Canvas y goes down, so dy < 0 is Up. Canvas x goes right, so dx < 0 is Left.
        fwd_fraction = -dy / self.joy_radius
        lat_fraction = -dx / self.joy_radius

        with self.lock:
            self.lin_vel_x = fwd_fraction * self.max_lin_vel_x
            self.lin_vel_y = lat_fraction * self.max_lin_vel_y

    def reset_knob_visuals(self):
        self.canvas.coords(
            self.knob,
            self.center - self.knob_radius,
            self.center - self.knob_radius,
            self.center + self.knob_radius,
            self.center + self.knob_radius
        )

    def on_key_press(self, event):
        key = event.keysym.lower()
        if key in self.keys_pressed:
            self.keys_pressed[key] = True

    def on_key_release(self, event):
        key = event.keysym.lower()
        if key in self.keys_pressed:
            self.keys_pressed[key] = False

    def emergency_stop(self, event=None):
        with self.lock:
            self.lin_vel_x = 0.0
            self.lin_vel_y = 0.0
            self.ang_vel = 0.0
        for k in self.keys_pressed:
            self.keys_pressed[k] = False
        self.reset_knob_visuals()

    def update_loop(self):
        if not self.running:
            return

        dt = 0.02  # 50 Hz tick rate
        accel = 1.5 * dt  # time to full speed ~0.3s
        decel = 3.0 * dt  # time to stop ~0.15s

        with self.lock:
            # 1. Update rotation (Q / E) - Keyboard only
            if self.keys_pressed['q']:
                self.ang_vel = min(self.max_ang_vel, self.ang_vel + accel)
            elif self.keys_pressed['e']:
                self.ang_vel = max(-self.max_ang_vel, self.ang_vel - accel)
            else:
                if self.ang_vel > 0:
                    self.ang_vel = max(0.0, self.ang_vel - decel)
                elif self.ang_vel < 0:
                    self.ang_vel = min(0.0, self.ang_vel + decel)

            # 2. Update velocities from keyboard if mouse is not dragging the joystick
            if not self.is_dragging:
                # Forward / Backward (W / S)
                if self.keys_pressed['w']:
                    self.lin_vel_x = min(self.max_lin_vel_x, self.lin_vel_x + accel)
                elif self.keys_pressed['s']:
                    self.lin_vel_x = max(-self.max_lin_vel_x, self.lin_vel_x - accel)
                else:
                    if self.lin_vel_x > 0:
                        self.lin_vel_x = max(0.0, self.lin_vel_x - decel)
                    elif self.lin_vel_x < 0:
                        self.lin_vel_x = min(0.0, self.lin_vel_x + decel)

                # Lateral Left / Right (A / D)
                if self.keys_pressed['a']:
                    self.lin_vel_y = min(self.max_lin_vel_y, self.lin_vel_y + accel)
                elif self.keys_pressed['d']:
                    self.lin_vel_y = max(-self.max_lin_vel_y, self.lin_vel_y - accel)
                else:
                    if self.lin_vel_y > 0:
                        self.lin_vel_y = max(0.0, self.lin_vel_y - decel)
                    elif self.lin_vel_y < 0:
                        self.lin_vel_y = min(0.0, self.lin_vel_y + decel)

                # Update the visual position of the joystick knob based on keyboard velocities
                dx = -(self.lin_vel_y / self.max_lin_vel_y) * self.joy_radius
                dy = -(self.lin_vel_x / self.max_lin_vel_x) * self.joy_radius
                self.canvas.coords(
                    self.knob,
                    self.center + dx - self.knob_radius,
                    self.center + dy - self.knob_radius,
                    self.center + dx + self.knob_radius,
                    self.center + dy + self.knob_radius
                )

            # Update Readout labels
            self.lbl_x.config(text=f"Forward (X):  {self.lin_vel_x:+.2f} m/s")
            self.lbl_y.config(text=f"Lateral (Y):  {self.lin_vel_y:+.2f} m/s")
            self.lbl_yaw.config(text=f"Rotation (Z): {self.ang_vel:+.2f} rad/s")

        # Schedule next tick
        self.root.after(20, self.update_loop)

    def get_commands(self):
        with self.lock:
            return self.lin_vel_x, self.lin_vel_y, self.ang_vel

    def on_close(self):
        self.running = False
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="mini_spot_walking")
    parser.add_argument("--ckpt", type=int, default=100)
    args = parser.parse_args()

    gs.init(backend=gs.cpu, logging_level="warning")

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

    # Monkey patch command generator to do nothing during interactive execution
    env.command_generator.update = lambda *args, **kwargs: None
    env.command_generator.reset_envs = lambda *args, **kwargs: None

    runner = OnPolicyRunner(env, train_cfg, log_dir, device=gs.device)
    runner.load(os.path.join(log_dir, f"model_{args.ckpt}.pt"))
    policy = runner.get_inference_policy(device=gs.device)

    # Spawn and start Joystick GUI in background thread
    gui = JoystickGUI()
    gui.start()

    obs_dict = env.reset()
    with torch.no_grad():
        while gui.running:
            # 1. Query current commands from Joystick GUI
            lin_vel_x, lin_vel_y, ang_vel = gui.get_commands()

            # 2. Overwrite environment commands buffer
            env.commands[:, 0] = lin_vel_x
            env.commands[:, 1] = lin_vel_y
            env.commands[:, 2] = ang_vel

            # 3. Predict actions
            actions = policy(obs_dict)

            # 4. Step simulation. Since env._resample_commands is patched, the environment
            # retains our manual commands when computing rewards and updating observations.
            obs_dict, rews, dones, infos = env.step(actions)
            policy.reset(dones)

            print("\n================ Observation (Policy Input) ================")
            print(obs_dict["policy"])
            
            actions = policy(obs_dict)
            
            print("================ Action (Network Output) ================")
            print(actions)


if __name__ == "__main__":
    main()
