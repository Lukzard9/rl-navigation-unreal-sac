from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple
from math import atan2

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from SynDataToolbox_DataHandler.syndatatoolbox_api.environment import Environment
from thesis_rl.unreal.config import AGENT_X_OFFSET, GOAL_RADIUS, MAX_STEPS, SYNC_SCALE_FACTOR, VELOCITY_CURRICULUM_THRESHOLD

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
    
    base_action_manager_name: str = "CoordinateActionManager(Robot{})"
    base_goal_action_manager_name: str = "CoordinateActionManager(Goal{})"
    action_type: str = "MOVETO"
    base_sensor_list: Tuple[str, ...] = (
        "RGBCamera(CameraSDT{})",
        "DepthCamera(DepthCameraSDT{})",
    )
    ue_origin_cm: Tuple[float, float, float] = (0.0, 0.0, 60.0)
    ue_to_meter: float = 100.0
    invert_y: bool = True
    normalize_depth: bool = True
    max_depth: float = 20.0

class AckermannUnrealEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 10}

    def __init__(
        self,
        num_agents: int = 1,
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
        self.num_agents = num_agents
        self.render_mode = render_mode
        self.unreal_config = unreal_config or UnrealRenderConfig()
        
        self.dt = dt
        self.noise_goal_std = noise_goal_std
        
        self.cars = [AckermannCar(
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
        ) for _ in range(self.num_agents)]
        
        self.goals = [(100.0, 100.0)] * self.num_agents
        self.abs_goals = np.array([[100.0, 100.0]] * self.num_agents, dtype=np.float32)
        self.goal_radius = GOAL_RADIUS
        self.action_space = spaces.Box(low=np.float32(-1.0), high=np.float32(1.0), shape=(self.num_agents, 2), dtype=np.float32)
        
        self.max_steps = MAX_STEPS
        self.current_steps = np.zeros(self.num_agents, dtype=int)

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
                "rgb": spaces.Box(low=0.0, high=1.0, shape=(self.num_agents, 224, 224, 3), dtype=np.float32),
                "depth": spaces.Box(
                    low=0.0,
                    high=1.0 if self.unreal_config.normalize_depth else self.unreal_config.max_depth * self.unreal_config.ue_to_meter,
                    shape=(self.num_agents, 224, 224, 1),
                    dtype=np.float32,
                ),
                "goal": spaces.Box(
                    low=np.array([[-np.inf, -np.inf]] * self.num_agents, dtype=np.float32),
                    high=np.array([[np.inf, np.inf]] * self.num_agents, dtype=np.float32),
                    dtype=np.float32,
                ),
                "goal_polar": spaces.Box(
                    low=np.array([[-np.inf, -np.inf]] * self.num_agents, dtype=np.float32),
                    high=np.array([[np.inf, np.inf]] * self.num_agents, dtype=np.float32),
                    dtype=np.float32,
                ),
                "critic_state": spaces.Box(
                    low=np.array([[-np.inf] * 4] * self.num_agents, dtype=np.float32),
                    high=np.array([[np.inf] * 4] * self.num_agents, dtype=np.float32),
                    dtype=np.float32,
                ),
                "obstacles": spaces.Box(
                    low=np.array([[-np.inf] * 40] * self.num_agents, dtype=np.float32),
                    high=np.array([[np.inf] * 40] * self.num_agents, dtype=np.float32),
                    dtype=np.float32,
                ),
            }
        )
        self.total_env_steps = 0
        self.velocity_curriculum_frame_threshold = VELOCITY_CURRICULUM_THRESHOLD

    @property
    def action_type(self) -> str:
        return self.unreal_config.action_type

    def get_action_manager_name(self, agent_id: int) -> str:
        return self.unreal_config.base_action_manager_name.format(agent_id)

    def get_goal_action_manager_name(self, agent_id: int) -> str:
        return self.unreal_config.base_goal_action_manager_name.format(agent_id)

    def get_sensor_list(self) -> Tuple[str, ...]:
        sensors = []
        for i in range(self.num_agents):
            for sensor in self.unreal_config.base_sensor_list:
                sensors.append(sensor.format(i))
        return tuple(sensors)

    def _reset_agent(self, i):
        self.current_steps[i] = 0
        self.cars[i].reset(position=[0.0, 0.0, 0.0], orientation=0.0, vel=0.0)
        
        distance = np.random.uniform(50.0, 65.0)
        angle = np.random.uniform(0.0, 2.0 * np.pi)
        
        rx = distance * np.cos(angle)
        ry = distance * np.sin(angle)

        self.abs_goals[i] = np.array([rx, ry], dtype=np.float32)
        self.goals[i] = (rx, ry)
    
    def partial_reset(self, indices: list[int]):
        for i in indices:
            self._reset_agent(i)
        self._sync_unreal()

        for agent_id in indices:
            manager_name = f"ObstacleResetManager(ObstacleResetManagerSDT{agent_id})"
            self._ue_env.reset(manager_name)

        obs, _ = self._sync_unreal()
        self._last_observation = obs
        return obs

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        
        for i in range(self.num_agents):
            self._reset_agent(i)

        self._sync_unreal()


        # Reset all agents
        agents_to_reset = list(range(self.num_agents))
        if agents_to_reset:
            for agent_id in agents_to_reset:
                manager_name = f"ObstacleResetManager(ObstacleResetManagerSDT{agent_id})"
                self._ue_env.reset(manager_name)
        
        obs, ue_hit = self._sync_unreal()
        self._last_observation = obs
        info = self._build_info(terminated=np.zeros(self.num_agents, dtype=bool), truncated=np.zeros(self.num_agents, dtype=bool))
        info["ue_hit"] = ue_hit
        
        return obs, info

    def step(self, action):

        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, self.action_space.low, self.action_space.high)
        
        self.current_steps += 1
        self.total_env_steps += 1
        current_total_frames = self.total_env_steps * self.num_agents
        use_vel_scaling = current_total_frames >= self.velocity_curriculum_frame_threshold
        
        rewards = np.zeros(self.num_agents, dtype=np.float32)
        terminated = np.zeros(self.num_agents, dtype=bool)
        
        for i in range(self.num_agents):
            old_distance_to_goal = np.hypot(self.goals[i][0], self.goals[i][1])

            desired_velocity = action[i][0] * self.cars[i].max_vel
            steering_angle = action[i][1] * self.cars[i].max_steering
            
            pose, yaw = self.cars[i].move(desired_velocity, steering_angle)
            car_x, car_y, _ = pose
            car_v = self.cars[i].velocity
            v_ratio = abs(car_v) / self.cars[i].max_vel
            
            dx_goal = self.abs_goals[i][0] - car_x
            dy_goal = self.abs_goals[i][1] - car_y
            new_goal_x =  np.cos(yaw) * dx_goal + np.sin(yaw) * dy_goal
            new_goal_y = -np.sin(yaw) * dx_goal + np.cos(yaw) * dy_goal
            self.goals[i] = (new_goal_x, new_goal_y)

            new_distance_to_goal = np.hypot(new_goal_x, new_goal_y)
            distance_factor = (old_distance_to_goal - new_distance_to_goal)

            angle_to_goal = atan2(new_goal_y, new_goal_x)
            goal_orientation_factor = np.cos(angle_to_goal)
            
            pot_r = min(1.0 * distance_factor, 1.0)
            reverse_p = 0.0
            if car_v < 0 and v_ratio > 0.5:
                reverse_p = - car_v**2

            if new_distance_to_goal < self.goal_radius:
                if use_vel_scaling:
                    win_bonus = 5.0 + 25.0 * (1.0 - v_ratio)
                else:
                    win_bonus = 30.0
                reward = win_bonus
                terminated[i] = True
            else:
                reward = pot_r + reverse_p            
            rewards[i] = reward

        truncated = self.current_steps >= self.max_steps

        obs, ue_hit = self._sync_unreal()

        obstacles_matrix = obs["obstacles"]

        for i in range(self.num_agents):
            v_ratio = abs(self.cars[i].velocity) / self.cars[i].max_vel
            if ue_hit[i]:
                if use_vel_scaling:
                    rewards[i] -= 30 + 30.0 * v_ratio
                else:
                    rewards[i] -= 60.0
                terminated[i] = True
            elif not terminated[i]: 
                agent_obstacles = obstacles_matrix[i]

                # Since distances are divided by 20 in _sync_unreal, 
                # 5 meters = 5.0 / 20.0 = 0.25 normalized.
                danger_threshold = 0.25 
                force_field_penalty = 0.0
                
                for j in range(20):
                    dist = agent_obstacles[j * 2]
                    
                    if 0.0 < dist < danger_threshold:
                        urgency = (np.exp(-dist) - np.exp(-danger_threshold)) / (1 - np.exp(-danger_threshold))
                        
                        if use_vel_scaling:
                            force_field_penalty -= 0.2 * urgency * v_ratio
                        else:
                            force_field_penalty -= 0.2 * urgency
                rewards[i] += force_field_penalty

        self._last_observation = obs
        info = self._build_info(terminated=terminated, truncated=truncated)
        info["ue_hit"] = ue_hit

        return obs, rewards, terminated, truncated, info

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
        action_dict_combined = {}
        
        for i in range(self.num_agents):
            car_position = np.asarray(self.cars[i].position, dtype=np.float32)
            car_orientation = float(self.cars[i].orientation)
            ue_action_car = self._sim_pose_to_ue_action(i, car_position, car_orientation)
            ue_action_goal = self._sim_pose_to_ue_action(i, self.abs_goals[i], 0.0)
            
            # Robot first, then Goal
            action_dict_combined[self.get_action_manager_name(i)] = {self.action_type: ue_action_car}
            action_dict_combined[self.get_goal_action_manager_name(i)] = {self.action_type: ue_action_goal}

        sensor_list = list(self.get_sensor_list())
        
        try:
            hit_bytes_raw, observations = self._ue_env.env_step(
                action_dict_combined,
                sensor_list,
            )
        except Exception as e:
            print(f"[DEBUG] CRASH during combined env_step! Error: {e}")
            raise

        hit_bytes = np.array([hit_bytes_raw[i*2] for i in range(self.num_agents)], dtype=np.uint8)
        
        rgbs = np.zeros((self.num_agents, 224, 224, 3), dtype=np.float32)
        depths = np.zeros((self.num_agents, 224, 224, 1), dtype=np.float32)
        
        for i in range(self.num_agents):
            rgbs[i] = np.asarray(observations[i*2], dtype=np.float32)
            depth_i = np.asarray(observations[i*2+1], dtype=np.float32)
            depth_i = np.nan_to_num(depth_i, nan=self.unreal_config.max_depth * self.unreal_config.ue_to_meter, posinf=self.unreal_config.max_depth * self.unreal_config.ue_to_meter)
            
            if self.unreal_config.normalize_depth:
                max_depth_cm = self.unreal_config.max_depth * self.unreal_config.ue_to_meter
                if max_depth_cm > 0:
                    depth_i = np.clip(depth_i, 0.0, max_depth_cm) / max_depth_cm
            depths[i] = depth_i

        normalized_goals = np.asarray(self.goals, dtype=np.float32) / SYNC_SCALE_FACTOR

        dists = np.hypot(normalized_goals[:, 0], normalized_goals[:, 1]) * SYNC_SCALE_FACTOR
        angles = np.arctan2(normalized_goals[:, 1], normalized_goals[:, 0])
        polar_goals = np.stack([dists / SYNC_SCALE_FACTOR, angles / np.pi], axis=-1).astype(np.float32)
        
        critic_states = np.zeros((self.num_agents, 4), dtype=np.float32)
        for i in range(self.num_agents):
            critic_states[i] = np.array([self.cars[i].velocity / self.cars[i].max_vel,
                                    getattr(self.cars[i], 'yaw_rate', 0.0) / (np.pi/2),
                                    getattr(self.cars[i], 'steering_angle', 0.0) / self.cars[i].max_steering,
                                    self.cars[i].acceleration / self.cars[i].max_acc],
                                    dtype=np.float32)

        obstacles_array = np.zeros((self.num_agents, 40), dtype=np.float32)
        for i in range(self.num_agents):
            try:
                obstacle_data_str = self._ue_env.get_obstacles(agent_id=i)
                if obstacle_data_str != "NONE" and obstacle_data_str != "ERROR:NoManager" and obstacle_data_str != "ERROR:InvalidActor":
                    obs_pairs = obstacle_data_str.split(";")
                    for j, obs_str in enumerate(obs_pairs[:20]):
                        parts = obs_str.split(",")
                        if len(parts) == 2:
                            dist_m = float(parts[0]) / self.unreal_config.ue_to_meter
                            dist = min(dist_m / SYNC_SCALE_FACTOR, 1.0)
                            angle = float(parts[1]) / 180.0
                            obstacles_array[i, j*2] = dist
                            obstacles_array[i, j*2+1] = angle
            except Exception as e:
                print(f"[DEBUG] CRASH during get_obstacles for agent {i}! Error: {e}")
                raise
        
        return {"rgb": rgbs, "depth": depths, "goal": normalized_goals, "goal_polar": polar_goals, "critic_state": critic_states, "obstacles": obstacles_array}, hit_bytes
    
    def _sim_pose_to_ue_action(self, agent_idx: int, position_m: Sequence[float], yaw_rad: float) -> list:
        origin_x, origin_y, origin_z = self.unreal_config.ue_origin_cm
        
        agent_offset_x = origin_x + (agent_idx * AGENT_X_OFFSET)

        x_cm = agent_offset_x + float(position_m[0]) * self.unreal_config.ue_to_meter
        y_cm = origin_y + ((-float(position_m[1]) if self.unreal_config.invert_y else float(position_m[1])) * self.unreal_config.ue_to_meter)
        z_cm = origin_z

        ue_yaw = -float(yaw_rad) if self.unreal_config.invert_y else float(yaw_rad)
        half_yaw = ue_yaw * 0.5
        quat = [0.0, 0.0, float(np.sin(half_yaw)), float(np.cos(half_yaw))]
        return [x_cm, y_cm, z_cm, *quat]

    def _build_info(self, terminated: np.ndarray, truncated: np.ndarray) -> Dict[str, Any]:
        info = {
            "terminated": terminated,
            "truncated": truncated,
            "car_position_m": np.zeros((self.num_agents, 3), dtype=np.float32),
            "car_orientation_rad": np.zeros(self.num_agents, dtype=float),
            "goal_relative": np.zeros((self.num_agents, 2), dtype=np.float32),
            "distance_to_goal": np.zeros(self.num_agents, dtype=float)
        }
        for i in range(self.num_agents):
            info["car_position_m"][i] = np.asarray(self.cars[i].position, dtype=np.float32)
            info["car_orientation_rad"][i] = float(self.cars[i].orientation)
            info["goal_relative"][i] = np.asarray(self.goals[i], dtype=np.float32)
            info["distance_to_goal"][i] = float(np.hypot(self.goals[i][0], self.goals[i][1]))
        return info
