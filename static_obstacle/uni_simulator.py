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
        self.goal = (10.0, 10.0)  # x, y relative to unicycle
        self.obstacle = (5.0, 5.0) # x, y relative to unicycle
        self.obstacle_radius = 0.5 

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        
        self.observation_space = spaces.Box( # Observation: [theta, goal_x, goal_y, obs_x, obs_y]
            low=np.array([-np.pi, -200, -200, -200, -200]),
            high=np.array([np.pi, 200, 200, 200, 200]),
            dtype=np.float32
        )
        self.max_steps = 1000
        self.current_step = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0

        self.state = [0.0, 0.0, 0.0]

        rx = np.random.uniform(3, 10.0)
        ry = np.random.uniform(3, 10.0)
        if np.random.rand() < 0.5:
            rx = -rx
        if np.random.rand() < 0.5:
            ry = -ry
        self.goal = (rx, ry)
        
        t = np.random.uniform(0.2, 0.8)
        self.obstacle = (t * rx, t * ry)

        return self._get_observation(), {}

    def step(self, action):
        self.current_step += 1

        v, omega = action
        x, y, theta = self.state
        goal_x, goal_y = self.goal
        obs_x, obs_y = self.obstacle

        new_x = x + v * np.cos(theta) * self.dt
        new_y = y + v * np.sin(theta) * self.dt
        new_theta = (theta + omega * self.dt + np.pi) % (2 * np.pi) - np.pi
        self.state = [new_x, new_y, new_theta]

        dtheta = omega * self.dt
        dx_goal = goal_x - v * self.dt
        new_goal_x =  np.cos(dtheta) * dx_goal + np.sin(dtheta) * goal_y
        new_goal_y = -np.sin(dtheta) * dx_goal + np.cos(dtheta) * goal_y
        self.goal = (new_goal_x, new_goal_y)

        dx_obs = obs_x - v * self.dt
        new_obs_x = np.cos(dtheta) * dx_obs + np.sin(dtheta) * obs_y
        new_obs_y = -np.sin(dtheta) * dx_obs + np.cos(dtheta) * obs_y
        self.obstacle = (new_obs_x, new_obs_y)

        old_distance_to_goal = np.hypot(goal_x, goal_y)
        new_distance_to_goal = np.hypot(new_goal_x, new_goal_y)
        distance_diff = old_distance_to_goal - new_distance_to_goal
        
        distance_to_obstacle = np.hypot(new_obs_x, new_obs_y)

        velocity_penalty = 0.5 * (v ** 2 + 0.2 * omega ** 2) * np.exp(-new_distance_to_goal)
        
        obstacle_penalty = 2.0 / (distance_to_obstacle + 0.1)

        reward = 10.0 * distance_diff - velocity_penalty - obstacle_penalty - 0.1

        terminated = False
        
        if distance_to_obstacle < self.obstacle_radius: #collision
            reward -= 500.0
            terminated = True
        elif new_distance_to_goal < 0.1 and (v ** 2 + omega ** 2) < 0.01:
            reward += 100.0
            terminated = True

        truncated = self.current_step >= self.max_steps

        return self._get_observation(), reward, terminated, truncated, self._get_info()

    def _get_observation(self):
        x, y, theta = self.state
        goal_x, goal_y = self.goal
        obs_x, obs_y = self.obstacle

        return np.array([theta, goal_x, goal_y, obs_x, obs_y], dtype=np.float32)

    def _get_info(self):
        return {
            "distance_to_goal": np.hypot(self.goal[0], self.goal[1]),
            "angle_to_goal": atan2(self.goal[1], self.goal[0]),
            "distance_to_obstacle": np.hypot(self.obstacle[0], self.obstacle[1])
        }