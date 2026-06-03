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
    max_depth: float = 2000.0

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
        self.insides = [False] * self.num_agents
        self.abs_goals = np.array([[100.0, 100.0]] * self.num_agents, dtype=np.float32)
        self.goal_radius = 2.0
        self.action_space = spaces.Box(low=np.float32(-1.0), high=np.float32(1.0), shape=(self.num_agents, 2), dtype=np.float32)
        
        self.max_steps = 200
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
                "rgb": spaces.Box(low=0.0, high=1.0, shape=(self.num_agents, 128, 128, 3), dtype=np.float32),
                "depth": spaces.Box(
                    low=0.0,
                    high=1.0 if self.unreal_config.normalize_depth else self.unreal_config.max_depth * self.unreal_config.ue_to_meter,
                    shape=(self.num_agents, 128, 128, 1),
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
                    low=np.array([[-np.inf] * 20 * self.num_agents] * self.num_agents, dtype=np.float32),
                    high=np.array([[np.inf] * 20 * self.num_agents] * self.num_agents, dtype=np.float32),
                    dtype=np.float32,
                ),
            }
        )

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
        self.cars[i].reset(position=[0.0, 0.0], orientation=0.0, vel=0.0)
        
        distance = np.random.uniform(50.0, 65.0)
        self.insides[i] = False
        angle = np.random.uniform(0.0, 2.0 * np.pi)
        
        # Ensure minimum distance between new goal and other goals to avoid overlapping? Not necessary since agents don't interact.
        rx = distance * np.cos(angle)
        ry = distance * np.sin(angle)

        self.abs_goals[i] = np.array([rx, ry], dtype=np.float32)
        self.goals[i] = (rx, ry)

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        
        for i in range(self.num_agents):
            self._reset_agent(i)

        obs, ue_hit = self._sync_unreal()
        self._last_observation = obs
        info = self._build_info(terminated=np.zeros(self.num_agents, dtype=bool), truncated=np.zeros(self.num_agents, dtype=bool))
        info["ue_hit"] = ue_hit

        # Reset all agents
        agents_to_reset = list(range(self.num_agents))
        self._ue_env.reset("ObstacleResetManager(ObstacleResetManagerSDT)", reset_settings=[f"({','.join(map(str, agents_to_reset))})"])
        
        
        return obs, info

    def step(self, action):

        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, self.action_space.low, self.action_space.high)
        
        self.current_steps += 1
        
        rewards = np.zeros(self.num_agents, dtype=np.float32)
        terminated = np.zeros(self.num_agents, dtype=bool)
        
        for i in range(self.num_agents):
            old_distance_to_goal = np.hypot(self.goals[i][0], self.goals[i][1])

            desired_velocity = action[i][0] * self.cars[i].max_vel
            steering_angle = action[i][1] * self.cars[i].max_steering
            
            pose, yaw = self.cars[i].move(desired_velocity, steering_angle)
            car_x, car_y = pose
            car_v = self.cars[i].velocity
            
            dx_goal = self.abs_goals[i][0] - car_x
            dy_goal = self.abs_goals[i][1] - car_y
            new_goal_x =  np.cos(yaw) * dx_goal + np.sin(yaw) * dy_goal
            new_goal_y = -np.sin(yaw) * dx_goal + np.cos(yaw) * dy_goal
            self.goals[i] = (new_goal_x, new_goal_y)

            new_distance_to_goal = np.hypot(new_goal_x, new_goal_y)
            distance_factor = (old_distance_to_goal - new_distance_to_goal)

            angle_to_goal = atan2(new_goal_y, new_goal_x)
            goal_orientation_factor = np.cos(angle_to_goal)
            
            goal_lin = -0.3 * (new_distance_to_goal / 10.0) /10
            goal_pos_lin = 0.5 * ((65 - new_distance_to_goal) / 65)
            goal_exp = 0.5 * np.exp(-3.0 * (new_distance_to_goal / 10.0)) /10
            orient_r = 0.5 * goal_orientation_factor * ((self.max_steps - self.current_steps[i]) / self.max_steps)
            pot_r = 0.5 * distance_factor
            steering_p = -0.5 * (action[i][1]**2)

            if new_distance_to_goal < self.goal_radius:
                win_bonus = 1.0 * (1.0 - abs(car_v) / self.cars[i].max_vel)
                reward = goal_pos_lin + 0.3 + win_bonus
                self.insides[i] = True
            else:
                reward = goal_pos_lin + orient_r + pot_r
                if self.insides[i]:
                    reward -= 3.0
                    
            rewards[i] = reward

        truncated = self.current_steps >= self.max_steps

        obs, ue_hit = self._sync_unreal()

        agents_to_reset = []
        for i in range(self.num_agents):
            if ue_hit[i]:
                rewards[i] -= 100.0 + 400.0 * (abs(self.cars[i].velocity) / self.cars[i].max_vel)
                terminated[i] = True
                
            if terminated[i] or truncated[i]:
                agents_to_reset.append(i)
                self._reset_agent(i)

        if agents_to_reset:
            self._ue_env.reset("ObstacleResetManager(ObstacleResetManagerSDT)", reset_settings=[f"({','.join(map(str, agents_to_reset))})"])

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
        action_dict_robots = {}
        action_dict_goals = {}
        
        for i in range(self.num_agents):
            car_position = np.asarray(self.cars[i].position, dtype=np.float32)
            car_orientation = float(self.cars[i].orientation)
            ue_action_car = self._sim_pose_to_ue_action(i, car_position, car_orientation)
            
            ue_action_goal = self._sim_pose_to_ue_action(i, self.abs_goals[i], 0.0)
            
            action_dict_robots[self.get_action_manager_name(i)] = {self.action_type: ue_action_car}
            action_dict_goals[self.get_goal_action_manager_name(i)] = {self.action_type: ue_action_goal}

        self._ue_env.env_step(
            action_dict_goals, 
            list(self.get_sensor_list())
        ) # Send goals first, ignoring sensors/hits here to avoid missing logic in SynDataToolbox

        hit_bytes, observations = self._ue_env.env_step(
            action_dict_robots,
            list(self.get_sensor_list()),
        )
        
        rgbs = np.zeros((self.num_agents, 128, 128, 3), dtype=np.float32)
        depths = np.zeros((self.num_agents, 128, 128, 1), dtype=np.float32)
        
        for i in range(self.num_agents):
            rgbs[i] = np.asarray(observations[i*2], dtype=np.float32)
            depth_i = np.asarray(observations[i*2+1], dtype=np.float32)
            depth_i = np.nan_to_num(depth_i, nan=self.unreal_config.max_depth * self.unreal_config.ue_to_meter, posinf=self.unreal_config.max_depth * self.unreal_config.ue_to_meter)
            
            if self.unreal_config.normalize_depth:
                max_depth_cm = self.unreal_config.max_depth * self.unreal_config.ue_to_meter
                if max_depth_cm > 0:
                    depth_i = np.clip(depth_i, 0.0, max_depth_cm) / max_depth_cm
            depths[i] = depth_i

        normalized_goals = np.asarray(self.goals, dtype=np.float32) / 20.0

        dists = np.hypot(normalized_goals[:, 0], normalized_goals[:, 1]) * 20.0
        angles = np.arctan2(normalized_goals[:, 1], normalized_goals[:, 0])
        polar_goals = np.stack([dists / 20.0, angles / np.pi], axis=-1).astype(np.float32)
        
        critic_states = np.zeros((self.num_agents, 4), dtype=np.float32)
        for i in range(self.num_agents):
            critic_states[i] = np.array([self.cars[i].velocity / self.cars[i].max_vel,
                                    getattr(self.cars[i], 'yaw_rate', 0.0) / (np.pi/2),
                                    getattr(self.cars[i], 'steering_angle', 0.0) / self.cars[i].max_steering,
                                    self.cars[i].acceleration / self.cars[i].max_acc],
                                    dtype=np.float32)

        # obstacles handling for multiple agents
        obstacles_array = np.zeros((self.num_agents, 20 * self.num_agents), dtype=np.float32)
        for i in range(self.num_agents):
            obstacle_data_str = self._ue_env.get_obstacles(agent_id=i)
            if obstacle_data_str != "NONE" and obstacle_data_str != "ERROR:NoManager" and obstacle_data_str != "ERROR:InvalidActor":
                obs_pairs = obstacle_data_str.split(";")
                for j, obs_str in enumerate(obs_pairs[:20]):
                    parts = obs_str.split(",")
                    if len(parts) == 2:
                        dist = float(parts[0]) / (30 * self.unreal_config.ue_to_meter) # Normalizza distanza
                        angle = float(parts[1]) / 180.0 # Normalizza angolo
                        obstacles_array[i, j*2] = dist
                        obstacles_array[i, j*2+1] = angle
        
        return {"rgb": rgbs, "depth": depths, "goal": normalized_goals, "goal_polar": polar_goals, "critic_state": critic_states, "obstacles": obstacles_array}, hit_bytes
    def _sim_pose_to_ue_action(self, agent_idx: int, position_m: Sequence[float], yaw_rad: float) -> list:
        origin_x, origin_y, origin_z = self.unreal_config.ue_origin_cm
        
        # Stagger each agent by 10,000 cm (100 meters, well outside normal 50m ranges) on the X-axis
        agent_offset_x = origin_x + (agent_idx * 100000.0)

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
            # info["car_position_m"][i] = np.asarray(self.cars[i].position, dtype=np.float32)
            info["car_orientation_rad"][i] = float(self.cars[i].orientation)
            info["goal_relative"][i] = np.asarray(self.goals[i], dtype=np.float32)
            info["distance_to_goal"][i] = float(np.hypot(self.goals[i][0], self.goals[i][1]))
        return info
