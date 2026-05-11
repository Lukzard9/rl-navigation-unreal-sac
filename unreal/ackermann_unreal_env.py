from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple
from math import atan2

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from syndatatoolbox_api.environment import Environment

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
        self.acceleration = max_acc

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
        beta = np.arctan(self.lb * np.tan(steering_angle) / (self.lb + self.lf))
        self.orientation += self.velocity * self.dt * np.cos(beta) * np.tan(steering_angle) / (self.lb + self.lf)
        self.orientation = np.fmod(self.orientation, 2 * np.pi)
        self.position[0] += self.velocity * self.dt * np.cos(beta + self.orientation)
        self.position[1] += self.velocity * self.dt * np.sin(beta + self.orientation)
        return self.position, self.orientation

    def reset(self, position, orientation, vel=0.0):
        self.position = np.array(position, dtype=float)
        self.orientation = np.fmod(orientation, 2 * np.pi)
        self.velocity = vel

@dataclass
class UnrealRenderConfig:
    address: str = "localhost"
    port: int = 9734
    action_manager_name: str = "CoordinateActionManager(CoordinateActionManagerRobot)"
    action_type: str = "MOVETO"
    sensor_list: Tuple[str, ...] = (
                "RGBCamera(CameraSDT)",
        "DepthCamera(DepthCameraSDT)",
    )
    ue_origin_cm: Tuple[float, float, float] = (0.0, 0.0, 60.0)
    ue_to_meter: float = 100.0
    invert_y: bool = True
    normalize_depth: bool = True
    max_depth: float = 200.0

class AckermannUnrealEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 10}

    def __init__(
        self,
        dt: float = 0.1,
        render_mode: Optional[str] = None,
        noise_goal_std: float = 0.2,
        noise_obstacle_std: float = 0.5,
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
        self.noise_obstacle_std = noise_obstacle_std
        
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
        self.abs_goal = np.array([100.0, 100.0], dtype=np.float32)
        self.goal_radius = 2.5
        
        self.num_obstacles = 3
        self.obstacle_radius = 5.0 
        self.obstacle_speed = np.zeros(self.num_obstacles)
        self.obstacle_direction = np.zeros(self.num_obstacles)
        self.obstacle_max_offset = np.zeros(self.num_obstacles)
        self.obstacle_min_offset = np.zeros(self.num_obstacles)
        self.obstacle_center_world = np.zeros((self.num_obstacles, 2), dtype=np.float32)
        self.obstacle_world = np.zeros((self.num_obstacles, 2), dtype=np.float32)
        self.obstacle_unit_world = np.zeros((self.num_obstacles, 2), dtype=np.float32)
        self.obstacle_perp_unit_world = np.zeros((self.num_obstacles, 2), dtype=np.float32)
        self.obstacle_angle = np.zeros(self.num_obstacles)
        
        self.trajectory_type = ["ellipse"] * self.num_obstacles
        self.line_direction = np.zeros((self.num_obstacles, 2), dtype=np.float32)
        self.sine_amplitude = np.zeros(self.num_obstacles)
        self.sine_direction = np.zeros((self.num_obstacles, 2), dtype=np.float32)
        self.obstacles = np.zeros((self.num_obstacles, 2), dtype=np.float32)

        self.action_space = spaces.Box(low=np.float32(-1.0), high=np.float32(1.0), shape=(2,), dtype=np.float32)
        
        self.max_steps = 300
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

        distance = np.random.uniform(10.0, 25.0)
        angle = np.random.uniform(0.0, 2.0 * np.pi)
        rx = distance * np.cos(angle)
        ry = distance * np.sin(angle)

        goal_norm = np.hypot(rx, ry)
        self.abs_goal = np.array([rx, ry], dtype=np.float32)
        self.goal = (rx, ry)
        
        # t_ranges = [(0.25, 0.3), (0.4, 0.5), (0.5, 0.65)]
        # # for i in range(self.num_obstacles):
            # t = np.random.uniform(*t_ranges[i])
            # spawn = np.array([t * rx, t * ry], dtype=np.float32)

            # self.obstacle_speed[i] = np.random.uniform(0.6, 0.8)
            # self.obstacle_direction[i] = 1.0 if np.random.rand() < 0.5 else -1.0
            # self.obstacle_max_offset[i] = goal_norm * np.random.uniform(0.35, 0.55)
            # self.obstacle_min_offset[i] = self.obstacle_max_offset[i] * np.random.uniform(0.05, 0.15)
            # self.obstacle_angle[i] = np.random.uniform(0, 2 * np.pi)

            # if goal_norm > 1e-8:
            #     base_unit = np.array([rx, ry], dtype=np.float32) / goal_norm
            #     base_perp = np.array([-ry, rx], dtype=np.float32) / goal_norm
            # else:
            #     base_unit = np.array([1.0, 0.0], dtype=np.float32)
            #     base_perp = np.array([0.0, 1.0], dtype=np.float32)
                
            # orthogonal_offset = np.random.uniform(-1.0, 1.0) * goal_norm * 0.25
            # self.obstacle_center_world[i] = spawn + orthogonal_offset * base_perp
            
            # ellipse_rotation = np.random.uniform(-np.pi / 8, np.pi / 8)
            # c, s = np.cos(ellipse_rotation), np.sin(ellipse_rotation)
            # self.obstacle_unit_world[i] = c * base_unit + s * base_perp
            # self.obstacle_perp_unit_world[i] = -s * base_unit + c * base_perp

            # self.trajectory_type[i] = np.random.choice(["ellipse", "line", "sine"])
            
            # if self.trajectory_type[i] == "ellipse":
            #     self.obstacle_world[i] = self.obstacle_center_world[i] + (
            #         self.obstacle_max_offset[i] * np.cos(self.obstacle_angle[i]) * self.obstacle_perp_unit_world[i] +
            #         self.obstacle_min_offset[i] * np.sin(self.obstacle_angle[i]) * self.obstacle_unit_world[i]
            #     )
            # elif self.trajectory_type[i] == "line":
            #     self.line_direction[i] = self.obstacle_perp_unit_world[i] * (1 if np.random.rand() < 0.5 else -1)
            #     self.obstacle_world[i] = self.obstacle_center_world[i] + self.obstacle_max_offset[i] * np.sin(self.obstacle_angle[i]) * self.line_direction[i]
            # else:
            #     self.sine_amplitude[i] = self.obstacle_min_offset[i] * 1.5
            #     self.line_direction[i] = self.obstacle_perp_unit_world[i] * (1 if np.random.rand() < 0.5 else -1)
            #     self.sine_direction[i] = self.obstacle_unit_world[i]
            #     self.obstacle_world[i] = self.obstacle_center_world[i] + self.obstacle_max_offset[i] * np.sin(self.obstacle_angle[i]) * self.line_direction[i] + self.sine_amplitude[i] * np.cos(self.obstacle_angle[i] * 2.0) * self.sine_direction[i]
                
            # self.obstacles[i] = self.obstacle_world[i]

        obs, ue_hit = self._sync_unreal()
        self._last_observation = obs
        info = self._build_info(terminated=False, truncated=False)
        info["ue_hit"] = ue_hit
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

        # for i in range(self.num_obstacles):
        # if np.random.rand() < 0.005:
        # self.obstacle_direction[i] *= -1.0
        # 
        # current_speed = self.obstacle_speed[i] * (1.0 + 0.5 * np.sin(self.current_step * self.dt))
        # self.obstacle_angle[i] += self.obstacle_direction[i] * current_speed * self.dt
        # 
        # if self.trajectory_type[i] == "ellipse":
        # self.obstacle_world[i] = self.obstacle_center_world[i] + (
        # self.obstacle_max_offset[i] * np.cos(self.obstacle_angle[i]) * self.obstacle_perp_unit_world[i] +
        # self.obstacle_min_offset[i] * np.sin(self.obstacle_angle[i]) * self.obstacle_unit_world[i]
        # )
        # elif self.trajectory_type[i] == "line":
        # self.obstacle_world[i] = self.obstacle_center_world[i] + self.obstacle_max_offset[i] * np.sin(self.obstacle_angle[i]) * self.line_direction[i]
        # else:
        # self.obstacle_world[i] = self.obstacle_center_world[i] + self.obstacle_max_offset[i] * np.sin(self.obstacle_angle[i]) * self.line_direction[i] + self.sine_amplitude[i] * np.cos(self.obstacle_angle[i] * 2.0) * self.sine_direction[i]
        # 
        # dx_obs_world = self.obstacle_world[i][0] - car_x
        # dy_obs_world = self.obstacle_world[i][1] - car_y
        # new_obs_x =  np.cos(yaw) * dx_obs_world + np.sin(yaw) * dy_obs_world
        # new_obs_y = -np.sin(yaw) * dx_obs_world + np.cos(yaw) * dy_obs_world
        # self.obstacles[i] = [new_obs_x, new_obs_y]

        distances_to_obstacles = np.linalg.norm(self.obstacles, axis=1)
        new_distance_to_goal = np.hypot(new_goal_x, new_goal_y)
        distance_factor = (old_distance_to_goal - new_distance_to_goal) * 0.2

        angle_to_goal = atan2(new_goal_y, new_goal_x)
        goal_orientation_factor = np.cos(angle_to_goal)
        
        goal_lin = -0.3 * (new_distance_to_goal / 10.0)
        goal_exp = 0.0 * np.exp(-3.0 * (new_distance_to_goal / 10.0))
        orient_r = 0.5 * goal_orientation_factor * ((self.max_steps - self.current_step) / self.max_steps)
        pot_r = 2.0 * distance_factor
        steering_p = -0.5 * (action[1]**2)
        
        # Ignored obstacles for now
        obstacle_penalties = np.zeros(self.num_obstacles)

        terminated = False
        if new_distance_to_goal < self.goal_radius:
            win_bonus = 50.0 + 500.0 * (1.0 - abs(car_v) / self.car.max_vel)
            reward = win_bonus
            terminated = True
        else:
            # reward = goal_lin + goal_exp + orient_r + pot_r + steering_p - np.sum(obstacle_penalties)
            reward = goal_lin + pot_r

        truncated = self.current_step >= self.max_steps

        obs, ue_hit = self._sync_unreal()
        self._last_observation = obs
        info = self._build_info(terminated=terminated, truncated=truncated)
        info["ue_hit"] = ue_hit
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

        hit, observations = self._ue_env.env_step(
            {
                self.action_manager_name: {self.action_type: ue_action_car},
                "CoordinateActionManager(CoordinateActionManagerGoal)": {self.action_type: ue_action_goal}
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

        return {"rgb": rgb, "depth": depth, "goal": np.asarray(self.goal, dtype=np.float32)}, hit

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
            "obstacles_relative": np.asarray(self.obstacles, dtype=np.float32).copy(),
            "distance_to_goal": float(np.hypot(self.goal[0], self.goal[1])),
            "distance_to_obstacle": float(np.linalg.norm(self.obstacles, axis=1).min()),
        }
