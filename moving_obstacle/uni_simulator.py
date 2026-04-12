from math import atan2

import numpy as np
import gymnasium
from gymnasium import spaces

class UnicycleSimulator(gymnasium.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(self, dt=0.1, render_mode=None):
        super().__init__()
        self.render_mode = render_mode
        self.dt = dt
        
        self.state = [0.0, 0.0, 0.0]  # x, y, theta
        self.current_v = 0.0
        self.current_omega = 0.0
        self.goal = (10.0, 10.0)  # x, y relative to unicycle
        self.obstacle = (5.0, 5.0) # x, y relative to unicycle
        self.obstacle_radius = 0.3 
        self.obstacle_speed = np.random.uniform(0.6, 1.2)
        self.obstacle_direction = 1.0
        self.obstacle_max_offset = np.random.uniform(0.6, 0.9) #1.0 1.8
        self.obstacle_center_world = np.array([5.0, 5.0], dtype=np.float32)
        self.obstacle_world = np.array([5.0, 5.0], dtype=np.float32)
        self.obstacle_unit_world = np.array([1.0, 0.0], dtype=np.float32)
        self.obstacle_perp_unit_world = np.array([0.0, 1.0], dtype=np.float32)
        self.obstacle_angle = 0.0

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        
        self.observation_space = spaces.Box( # Observation: [goal_x, goal_y, obs_x, obs_y]
            low=np.array([-200, -200, -200, -200]),
            high=np.array([200,  200,  200,  200]),
            dtype=np.float32
        )
        self.max_steps = 1000
        self.current_step = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0

        self.state = [0.0, 0.0, 0.0]
        self.current_v = 0.0
        self.current_omega = 0.0

        rx = np.random.uniform(3, 4.0)
        ry = np.random.uniform(3, 4.0)
        if np.random.rand() < 0.5:
            rx = -rx
        if np.random.rand() < 0.5:
            ry = -ry
        self.goal = (rx, ry)
        
        t = np.random.uniform(0.4, 0.6)
        spawn = np.array([t * rx, t * ry], dtype=np.float32)
        self.obstacle_center_world = spawn.copy()
        
        goal_norm = np.hypot(rx, ry)

        self.obstacle_speed = np.random.uniform(0.6, 1.2)
        self.obstacle_direction = 1.0 if np.random.rand() < 0.5 else -1.0
        # Scale the radius of the circular motion based on the starting distance to goal
        self.obstacle_max_offset = goal_norm * np.random.uniform(0.1, 0.2)
        self.obstacle_angle = np.random.uniform(0, 2 * np.pi)

        if goal_norm > 1e-8:
            self.obstacle_unit_world = np.array([rx, ry], dtype=np.float32) / goal_norm
            self.obstacle_perp_unit_world = np.array([-ry, rx], dtype=np.float32) / goal_norm
        else:
            self.obstacle_unit_world = np.array([1.0, 0.0], dtype=np.float32)
            self.obstacle_perp_unit_world = np.array([0.0, 1.0], dtype=np.float32)

        # Set initial obstacle position correctly on the circular trajectory (robot is at origin at start)
        self.obstacle_world = self.obstacle_center_world + self.obstacle_max_offset * (
            np.cos(self.obstacle_angle) * self.obstacle_perp_unit_world +
            np.sin(self.obstacle_angle) * self.obstacle_unit_world
        )
        self.obstacle = (self.obstacle_world[0], self.obstacle_world[1])

        return self._get_observation(), {}

    def step(self, action):
        self.current_step += 1
        
        v_target, omega_target = action
        
        # Apply simple inertia (max acceleration limits)
        max_v_acc = 1.0  # max linear acceleration (m/s^2)
        max_omega_acc = 2.0  # max angular acceleration (rad/s^2)
        
        v_diff = v_target - self.current_v
        omega_diff = omega_target - self.current_omega
        
        self.current_v += np.clip(v_diff, -max_v_acc * self.dt, max_v_acc * self.dt)
        self.current_omega += np.clip(omega_diff, -max_omega_acc * self.dt, max_omega_acc * self.dt)
        
        v = self.current_v
        omega = self.current_omega
        
        x, y, theta = self.state
        goal_x, goal_y = self.goal
        obs_x, obs_y = self.obstacle

        # Update unicycle state
        new_x = x + v * np.cos(theta) * self.dt 
        new_y = y + v * np.sin(theta) * self.dt 
        new_theta = (theta + omega * self.dt + np.pi) % (2 * np.pi) - np.pi
        self.state = [new_x, new_y, new_theta]

        # Update goal position relative to new unicycle state
        dtheta = omega * self.dt
        dx_goal = goal_x - v * self.dt
        new_goal_x =  np.cos(dtheta) * dx_goal + np.sin(dtheta) * goal_y
        new_goal_y = -np.sin(dtheta) * dx_goal + np.cos(dtheta) * goal_y
        self.goal = (new_goal_x, new_goal_y)

        # Move obstacle in world frame along a circular trajectory.
        self.obstacle_angle += self.obstacle_direction * self.obstacle_speed * self.dt
        self.obstacle_world = self.obstacle_center_world + self.obstacle_max_offset * (
            np.cos(self.obstacle_angle) * self.obstacle_perp_unit_world +
            np.sin(self.obstacle_angle) * self.obstacle_unit_world
        )

        # Express obstacle world position in current robot frame.
        dx_obs_world = self.obstacle_world[0] - new_x
        dy_obs_world = self.obstacle_world[1] - new_y
        new_obs_x =  np.cos(new_theta) * dx_obs_world + np.sin(new_theta) * dy_obs_world
        new_obs_y = -np.sin(new_theta) * dx_obs_world + np.cos(new_theta) * dy_obs_world

        self.obstacle = (new_obs_x, new_obs_y)

        old_distance_to_goal = np.hypot(goal_x, goal_y)
        new_distance_to_goal = np.hypot(new_goal_x, new_goal_y)
        distance_factor = (old_distance_to_goal - new_distance_to_goal) * 300 #0.5 --> 2.5

        angle_to_goal = atan2(new_goal_y, new_goal_x)
        goal_orientation_factor = np.cos(angle_to_goal)
        
        distance_to_obstacle = np.hypot(new_obs_x, new_obs_y)

        terminated = False
        if new_distance_to_goal < 0.1 :
            reward = 6.0 + 4.0 * (1.0 - abs(v)) * (1.0 - abs(omega))
        else:
            # reward = -1.0 * new_distance_to_goal + 1.0 * np.exp(-3 * new_distance_to_goal) + 1.0 * goal_orientation_factor + distance_factor
            reward = 3.0 * goal_orientation_factor + distance_factor

        reward -= 4.0 * np.exp(-3.0 * (distance_to_obstacle - self.obstacle_radius)) + 5.0 * np.exp(-5.0 * (distance_to_obstacle - self.obstacle_radius))

        if distance_to_obstacle < self.obstacle_radius: #collision
            reward -= 1000.0
            terminated = True

        reward = reward / 10.0
        truncated = self.current_step >= self.max_steps
        
        return self._get_observation(), reward, terminated, truncated, self._get_info()

    def _get_observation(self):
        goal_x, goal_y = self.goal
        obs_x, obs_y = self.obstacle

        return np.array([goal_x, goal_y, obs_x, obs_y], dtype=np.float32)

    def _get_info(self):
        return {
            "distance_to_goal": np.hypot(self.goal[0], self.goal[1]),
            "angle_to_goal": atan2(self.goal[1], self.goal[0]),
            "distance_to_obstacle": np.hypot(self.obstacle[0], self.obstacle[1])
        }