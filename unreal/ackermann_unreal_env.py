from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple
from math import atan2

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from SynDataToolbox_DataHandler.syndatatoolbox_api.environment import Environment

class AckermannCar:
    def __init__(self, mass=3.0, drag_coefficient=0.01, friction_coefficient=0.015, lf=1.5, lb=1.5, lw=1.0, dt=0.05, max_acc=10.0, max_vel=15.0, max_steering=np.pi/4):
        self.mass = mass
        self.drag_coefficient = drag_coefficient
        self.friction_coefficient = friction_coefficient
        self.lf = lf
        self.lb = lb
        self.lw = lw
        self.dt = dt
        self.max_acc = max_acc
        self.max_vel = max_vel
        self.max_steering = max_steering
        self.g = 9.81
        self.position = np.array([0.0, 0.0, 0.0])
        self.orientation = 0.0
        self.velocity = 0.0
        self.yaw_rate = 0.0
        self.acceleration = max_acc
        self.steering_angle = 0.0

    def set_acc(self, acc):
        self.acceleration = acc

    def move(self, desired_velocity, steering_angle, degrees=False, kmh=False):
        if kmh:
            desired_velocity = desired_velocity / 3.6
        vel_error = self.velocity - desired_velocity
        drag_force = self.drag_coefficient * self.velocity**2
        rolling_resistance = self.friction_coefficient * self.mass * self.g
        net_force = self.acceleration * self.mass - (drag_force + rolling_resistance)
        if abs(vel_error) > 0.1:
            self.velocity += (net_force / self.mass) * self.dt * (-np.sign(vel_error))
            self.velocity = np.clip(self.velocity, -self.max_vel, self.max_vel)
        if degrees:
            steering_angle = np.radians(steering_angle)
        steering_angle = np.clip(steering_angle, -self.max_steering, self.max_steering)
        self.steering_angle = steering_angle
        beta = np.arctan(self.lb * np.tan(steering_angle) / (self.lb + self.lf))
        self.yaw_rate = self.velocity * np.cos(beta) * np.tan(steering_angle) / (self.lb + self.lf)
        self.orientation += self.yaw_rate * self.dt
        self.orientation = np.fmod(self.orientation, 2 * np.pi)
        self.position[0] += self.velocity * self.dt * np.cos(beta + self.orientation)
        self.position[1] += self.velocity * self.dt * np.sin(beta + self.orientation)
        return self.position, self.orientation

    def reset(self, position, orientation, vel=0.0):
        self.position = np.array(position, dtype=float)
        self.orientation = np.fmod(orientation, 2 * np.pi)
        self.velocity = vel
        self.yaw_rate = 0.0
        self.steering_angle = 0.0

@dataclass
class UnrealRenderConfig:
    address: str = "localhost"
    port: int = 9734
    action_manager_name: str = "CoordinateActionManager(Robot)"
    action_type: str = "MOVETO"
    sensor_list: Tuple[str, ...] = (
                "RGBCamera(CameraSDT)",
        "DepthCamera(DepthCameraSDT)",
    )
    ue_origin_cm: Tuple[float, float, float] = (0.0, 0.0, 60.0)
    ue_to_meter: float = 100.0
    invert_y: bool = True
    normalize_depth: bool = True
    max_depth: float = 2000.0

class AckermannUnrealEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 10}

    def __init__(
        self,
        dt: float = 0.1,
        render_mode: Optional[str] = None,
        noise_goal_std: float = 0.2,
        mass: float = 3.0,
        drag_coefficient: float = 0.0,
        friction_coefficient: float = 0.0,
        lf: float = 1.5,
        lb: float = 1.5,
        lw: float = 1.0,
        max_acc: float = 10.0,
        max_vel: float = 15.0,
        max_steering: float = np.radians(30.0),
        unreal_config: Optional[UnrealRenderConfig] = None,
        setup: Optional[dict] = None,
    ):
        super().__init__()
        self.render_mode = render_mode
        self.unreal_config = unreal_config or UnrealRenderConfig()
        
        self.dt = dt
        self.noise_goal_std = noise_goal_std
        
        self.car = AckermannCar(
            mass=mass, 
            drag_coefficient=drag_coefficient, 
            friction_coefficient=friction_coefficient, 
            lf=lf, 
            lb=lb, 
            lw=lw, 
            dt=dt, 
            max_acc=max_acc, 
            max_vel=max_vel, 
            max_steering=max_steering
        )
        
        self.goal = (100.0, 100.0)
        self.inside = False
        self.abs_goal = np.array([100.0, 100.0], dtype=np.float32)
        self.goal_radius = 2.0
        self.action_space = spaces.Box(low=np.float32(-1.0), high=np.float32(1.0), shape=(2,), dtype=np.float32)
        
        self.max_steps = 200
        self.current_step = 0

        self._setup = setup or {
            "show": "None",
            "image_folder_path": "None",
            "mask_folder_path": "None",
            "mask_colorized": "RGB",
            "format_output_mask": ".png",
            "segmentation_video_path": "None",
            "bounding_box_file_path": "None",
            "bounding_box_print_output": "True",
            "video_path": "None",
            "render": "None",
            "max_depth": self.unreal_config.max_depth,
        }

        self._ue_env = Environment(
            port=self.unreal_config.port,
            address=self.unreal_config.address,
            setup=self._setup,
        )
        self._last_observation: Optional[Dict[str, np.ndarray]] = None

        self.observation_space = spaces.Dict(
            {
                "rgb": spaces.Box(low=0.0, high=1.0, shape=(128, 128, 3), dtype=np.float32),
                "depth": spaces.Box(
                    low=0.0,
                    high=1.0 if self.unreal_config.normalize_depth else self.unreal_config.max_depth * self.unreal_config.ue_to_meter,
                    shape=(128, 128, 1),
                    dtype=np.float32,
                ),
                "goal": spaces.Box(
                    low=np.array([-np.inf, -np.inf], dtype=np.float32),
                    high=np.array([np.inf, np.inf], dtype=np.float32),
                    dtype=np.float32,
                ),
                "goal_polar": spaces.Box(
                    low=np.array([-np.inf, -np.inf], dtype=np.float32),
                    high=np.array([np.inf, np.inf], dtype=np.float32),
                    dtype=np.float32,
                ),
                "critic_state": spaces.Box(
                    low=np.array([-np.inf] * 4, dtype=np.float32),
                    high=np.array([np.inf] * 4, dtype=np.float32),
                    dtype=np.float32,
                ),
                "obstacles": spaces.Box(
                    low=np.array([-np.inf] * 40, dtype=np.float32), # Fino a 20 ostacoli (dist_norm, ang_norm)
                    high=np.array([np.inf] * 40, dtype=np.float32),
                    dtype=np.float32,
                ),
            }
        )

    @property
    def action_manager_name(self) -> str:
        return self.unreal_config.action_manager_name

    @property
    def action_type(self) -> str:
        return self.unreal_config.action_type

    @property
    def sensor_list(self) -> Tuple[str, ...]:
        return self.unreal_config.sensor_list

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self.current_step = 0
        self.car.reset(position=[0.0, 0.0], orientation=0.0, vel=0.0)

        distance = np.random.uniform(50.0, 65.0)
        self.inside = False
        angle = np.random.uniform(0.0, 2.0 * np.pi)
        rx = distance * np.cos(angle)
        ry = distance * np.sin(angle)

        goal_norm = np.hypot(rx, ry)
        self.abs_goal = np.array([rx, ry], dtype=np.float32)
        self.goal = (rx, ry)

        obs, ue_hit = self._sync_unreal()
        self._last_observation = obs
        info = self._build_info(terminated=False, truncated=False)
        info["ue_hit"] = ue_hit

        self._ue_env.reset("ObstacleResetManager(ObstacleResetManagerSDT)")
        
        
        return obs, info

    def step(self, action):

        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, self.action_space.low, self.action_space.high)
        
        self.current_step += 1
        old_distance_to_goal = np.hypot(self.goal[0], self.goal[1])

        desired_velocity = action[0] * self.car.max_vel
        steering_angle = action[1] * self.car.max_steering
        
        pose, yaw = self.car.move(desired_velocity, steering_angle)
        car_x, car_y = pose
        car_v = self.car.velocity
        
        dx_goal = self.abs_goal[0] - car_x
        dy_goal = self.abs_goal[1] - car_y
        new_goal_x =  np.cos(yaw) * dx_goal + np.sin(yaw) * dy_goal
        new_goal_y = -np.sin(yaw) * dx_goal + np.cos(yaw) * dy_goal
        self.goal = (new_goal_x, new_goal_y)

        new_distance_to_goal = np.hypot(new_goal_x, new_goal_y)
        distance_factor = (old_distance_to_goal - new_distance_to_goal)

        angle_to_goal = atan2(new_goal_y, new_goal_x)
        goal_orientation_factor = np.cos(angle_to_goal)
        
        goal_lin = -0.3 * (new_distance_to_goal / 10.0) /10
        goal_pos_lin = 0.5 * ((65 - new_distance_to_goal) / 65)
        goal_exp = 0.5 * np.exp(-3.0 * (new_distance_to_goal / 10.0)) /10
        orient_r = 0.5 * goal_orientation_factor * ((self.max_steps - self.current_step) / self.max_steps)
        pot_r = 0.5 * distance_factor
        steering_p = -0.5 * (action[1]**2)

        terminated = False
        if new_distance_to_goal < self.goal_radius:
            win_bonus = 1.0 * (1.0 - abs(car_v) / self.car.max_vel)
            reward = goal_pos_lin + 0.3 + win_bonus
            self.inside = True
            # terminated = True
        else:
            reward = goal_pos_lin + orient_r + pot_r
            if self.inside:
                reward -= 3.0

        # print(f"Reward: {reward:.2f} | Goal Lin: {goal_lin:.2f} | Goal Pos Lin: {goal_pos_lin:.2f} | Goal Exp: {goal_exp:.2f} | Orient R: {orient_r:.2f} | Pot R: {pot_r:.2f} | Steering P: {steering_p:.2f} | Action: [{action[0]:.2f}, {action[1]:.2f}]")

        truncated = self.current_step >= self.max_steps

        obs, ue_hit = self._sync_unreal()

        if ue_hit:
            reward -= 100.0 + 400.0 * (abs(car_v) / self.car.max_vel)
            terminated = True

        self._last_observation = obs
        info = self._build_info(terminated=terminated, truncated=truncated)
        info["ue_hit"] = ue_hit
        
        # if self.current_step % 20 == 0 or terminated:
        # if terminated:
        #     print(f"[ENV DEBUG - STEP {self.current_step}] Pos: ({car_x:.2f},{car_y:.2f}) | Yaw: {yaw:.2f} | Vel: {car_v:.2f}")
        #     print(f"                       Dist to Goal: {new_distance_to_goal:.2f} | Action: [{action[0]:.2f}, {action[1]:.2f}] | Desired Vel: {desired_velocity:.2f} | Reward: {reward:.2f} | Terminated: {terminated}")


        return obs, reward, terminated, truncated, info

    def render(self):
        return self._last_observation

    def close(self):
        if self._ue_env is not None:
            try:
                if hasattr(self._ue_env, "disconnect"):
                    self._ue_env.disconnect()
                elif hasattr(self._ue_env, "close_connection"):
                    self._ue_env.close_connection()
                elif hasattr(self._ue_env, "close"):
                    self._ue_env.close()
            finally:
                self._ue_env = None

    def _sync_unreal(self) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        car_position = np.asarray(self.car.position, dtype=np.float32)
        car_orientation = float(self.car.orientation)
        ue_action_car = self._sim_pose_to_ue_action(car_position, car_orientation)
        
        # Absolute goal mapped to UE
        ue_action_goal = self._sim_pose_to_ue_action(self.abs_goal, 0.0)

        self._ue_env.perform_action(
            "CoordinateActionManager(Goal)", 
            {self.action_type: ue_action_goal}
        )

        hit, observations = self._ue_env.env_step(
            {
                self.action_manager_name: {self.action_type: ue_action_car}
            },
            list(self.sensor_list),
        )
        
        rgb = np.asarray(observations[0], dtype=np.float32)
        depth = np.asarray(observations[1], dtype=np.float32)

        # Clean NaN/Inf values that Unreal Engine's Scene Capture sometimes returns for far distance skies
        depth = np.nan_to_num(depth, nan=self.unreal_config.max_depth * self.unreal_config.ue_to_meter, posinf=self.unreal_config.max_depth * self.unreal_config.ue_to_meter)
        
        if self.unreal_config.normalize_depth:
            max_depth_cm = self.unreal_config.max_depth * self.unreal_config.ue_to_meter
            # Prevent Division by zero
            if max_depth_cm > 0:
                depth = np.clip(depth, 0.0, max_depth_cm) / max_depth_cm

        normalized_goal = np.asarray(self.goal, dtype=np.float32) / 20.0

        dist = np.hypot(self.goal[0], self.goal[1])
        angle = np.arctan2(self.goal[1], self.goal[0])
        polar_goal = np.array([dist / 20.0, angle / np.pi], dtype=np.float32)
        critic_state = np.array([self.car.velocity / self.car.max_vel,
                                getattr(self.car, 'yaw_rate', 0.0) / (np.pi/2),
                                getattr(self.car, 'steering_angle', 0.0) / self.car.max_steering,
                                self.car.acceleration / self.car.max_acc],
                                dtype=np.float32)

        obstacle_data_str = self._ue_env.get_obstacles()
        obstacles_array = np.zeros(40, dtype=np.float32) # Fino a 20 ostacoli
        if obstacle_data_str != "NONE" and obstacle_data_str != "ERROR:NoManager" and obstacle_data_str != "ERROR:InvalidActor":
            obs_pairs = obstacle_data_str.split(";")
            for i, obs_str in enumerate(obs_pairs[:20]):
                parts = obs_str.split(",")
                if len(parts) == 2:
                    dist = float(parts[0]) / (30 * self.unreal_config.ue_to_meter) # Normalizza distanza
                    angle = float(parts[1]) / 180.0 # Normalizza angolo
                    obstacles_array[i*2] = dist
                    obstacles_array[i*2+1] = angle

        return {"rgb": rgb, "depth": depth, "goal": normalized_goal, "goal_polar": polar_goal, "critic_state": critic_state, "obstacles": obstacles_array}, hit
    def _sim_pose_to_ue_action(self, position_m: Sequence[float], yaw_rad: float) -> list:
        origin_x, origin_y, origin_z = self.unreal_config.ue_origin_cm
        x_cm = origin_x + float(position_m[0]) * self.unreal_config.ue_to_meter
        y_cm = origin_y + ((-float(position_m[1]) if self.unreal_config.invert_y else float(position_m[1])) * self.unreal_config.ue_to_meter)
        z_cm = origin_z

        ue_yaw = -float(yaw_rad) if self.unreal_config.invert_y else float(yaw_rad)
        half_yaw = ue_yaw * 0.5
        quat = [0.0, 0.0, float(np.sin(half_yaw)), float(np.cos(half_yaw))]
        return [x_cm, y_cm, z_cm, *quat]

    def _build_info(self, terminated: bool, truncated: bool) -> Dict[str, Any]:
        car_position = np.asarray(self.car.position, dtype=np.float32)
        
        return {
            "terminated": terminated,
            "truncated": truncated,
            "car_position_m": car_position.copy(),
            "car_orientation_rad": float(self.car.orientation),
            "goal_relative": np.asarray(self.goal, dtype=np.float32).copy(),
            "distance_to_goal": float(np.hypot(self.goal[0], self.goal[1]))
        }
