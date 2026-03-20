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
        self.goal = (2.0, 2.0) # x, y relative to unicycle
        
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32), 
            high=np.array([1.0, 1.0], dtype=np.float32), 
            dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=np.array([-200, -200], dtype=np.float32),
            high=np.array([200, 200], dtype=np.float32),
            dtype=np.float32    
        )
        self.max_steps = 1000
        self.current_step = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0

        self.state = [0.0, 0.0, 0.0]
        
        rx = np.random.uniform(-4.0, 4.0)
        ry = np.random.uniform(-4.0, 4.0)
        self.goal = (rx, ry)

        return self._get_observation(), {}

    def step(self, action):
        self.current_step += 1
        
        v, omega = action
        x, y, theta = self.state
        goal_x, goal_y = self.goal

        # Update unicycle state
        new_x = x + v * np.cos(theta) * self.dt 
        new_y = y + v * np.sin(theta) * self.dt 
        new_theta = (theta + omega * self.dt + np.pi) % (2 * np.pi) - np.pi
        self.state = [new_x, new_y, new_theta]

        # Update goal position relative to new unicycle state
        dtheta = omega * self.dt
        dx = goal_x - v * self.dt
        new_goal_x =  np.cos(dtheta) * dx + np.sin(dtheta) * goal_y
        new_goal_y = -np.sin(dtheta) * dx + np.cos(dtheta) * goal_y
        self.goal = (new_goal_x, new_goal_y)

        new_distance_to_goal = np.hypot(new_goal_x, new_goal_y)
        
        angle_to_goal = atan2(new_goal_y, new_goal_x)
        orientation_factor = np.cos(angle_to_goal)

        if new_distance_to_goal < 0.1 :
            reward = 2 + np.exp(-3 * new_distance_to_goal) * (1.0 - abs(v)) * (1.0 - abs(omega))
        elif new_distance_to_goal <= 1.0: 
            reward = 1.0 + np.exp(-3 * new_distance_to_goal)
        else:
            reward = -0.25 * new_distance_to_goal + orientation_factor

        terminated = False    
        truncated = self.current_step >= self.max_steps
        
        return self._get_observation(), reward, terminated, truncated, self._get_info()

    def _get_observation(self):
        goal_x, goal_y = self.goal

        return np.array([goal_x, goal_y], dtype=np.float32)
    
    def _get_info(self):
        return {
            "distance_to_goal": np.hypot(self.goal[0], self.goal[1]),
            "angle_to_goal": atan2(self.goal[1], self.goal[0]) 
        }