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
        self.obstacle_speed = np.random.uniform(0.6, 1.0)
        self.obstacle_direction = 1.0
        self.obstacle_max_offset = np.random.uniform(0.6, 0.9) #1.0 1.8
        self.obstacle_min_offset = np.random.uniform(0.3, 0.5)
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
        
        goal_norm = np.hypot(rx, ry)

        self.obstacle_speed = np.random.uniform(0.6, 1.0)
        self.obstacle_direction = 1.0 if np.random.rand() < 0.5 else -1.0
        # Scale the radius of the circular motion based on the starting distance to goal
        self.obstacle_max_offset = goal_norm * np.random.uniform(0.1, 0.3)
        self.obstacle_min_offset = self.obstacle_max_offset * np.random.uniform(0.3, 0.7)
        self.obstacle_angle = np.random.uniform(0, 2 * np.pi)

        if goal_norm > 1e-8:
            base_unit = np.array([rx, ry], dtype=np.float32) / goal_norm
            base_perp = np.array([-ry, rx], dtype=np.float32) / goal_norm
        else:
            base_unit = np.array([1.0, 0.0], dtype=np.float32)
            base_perp = np.array([0.0, 1.0], dtype=np.float32)
            
        # 2. Randomizing the Trajectory Center (orthogonal shift)
        orthogonal_offset = np.random.uniform(-0.5, 0.5) * goal_norm * 0.2
        self.obstacle_center_world = spawn + orthogonal_offset * base_perp
        
        # 1. Varying the Ellipse Orientation
        ellipse_rotation = np.random.uniform(-np.pi / 4, np.pi / 4)
        c, s = np.cos(ellipse_rotation), np.sin(ellipse_rotation)
        self.obstacle_unit_world = c * base_unit + s * base_perp
        self.obstacle_perp_unit_world = -s * base_unit + c * base_perp

        # Set initial obstacle position correctly on the elliptical trajectory (robot is at origin at start)
        self.trajectory_type = np.random.choice(["ellipse", "line", "sine"])
        
        if self.trajectory_type == "ellipse":
            self.obstacle_world = self.obstacle_center_world + (
                self.obstacle_max_offset * np.cos(self.obstacle_angle) * self.obstacle_perp_unit_world +
                self.obstacle_min_offset * np.sin(self.obstacle_angle) * self.obstacle_unit_world
            )
        elif self.trajectory_type == "line":
            self.line_direction = self.obstacle_perp_unit_world * (1 if np.random.rand() < 0.5 else -1)
            self.obstacle_world = self.obstacle_center_world + self.obstacle_max_offset * np.sin(self.obstacle_angle) * self.line_direction
        else: # sine
            self.sine_amplitude = self.obstacle_min_offset * 1.5
            self.line_direction = self.obstacle_perp_unit_world * (1 if np.random.rand() < 0.5 else -1)
            self.sine_direction = self.obstacle_unit_world
            self.obstacle_world = self.obstacle_center_world + self.obstacle_max_offset * np.sin(self.obstacle_angle) * self.line_direction + self.sine_amplitude * np.cos(self.obstacle_angle * 2.0) * self.sine_direction
            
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

        # 6. Sudden Direction Changes
        if np.random.rand() < 0.005:
            self.obstacle_direction *= -1.0
            
        # 3. Dynamic or Oscillating Speed
        current_speed = self.obstacle_speed * (1.0 + 0.5 * np.sin(self.current_step * self.dt))

        # Move obstacle in world frame along its trajectory.
        self.obstacle_angle += self.obstacle_direction * current_speed * self.dt
        if getattr(self, "trajectory_type", "ellipse") == "ellipse":
            self.obstacle_world = self.obstacle_center_world + (
                self.obstacle_max_offset * np.cos(self.obstacle_angle) * self.obstacle_perp_unit_world +
                self.obstacle_min_offset * np.sin(self.obstacle_angle) * self.obstacle_unit_world
            )
        elif self.trajectory_type == "line":
            self.obstacle_world = self.obstacle_center_world + self.obstacle_max_offset * np.sin(self.obstacle_angle) * getattr(self, "line_direction", self.obstacle_perp_unit_world)
        else: # sine
            self.obstacle_world = self.obstacle_center_world + self.obstacle_max_offset * np.sin(self.obstacle_angle) * getattr(self, "line_direction", self.obstacle_perp_unit_world) + getattr(self, "sine_amplitude", self.obstacle_min_offset * 1.5) * np.cos(self.obstacle_angle * 2.0) * getattr(self, "sine_direction", self.obstacle_unit_world)

        # Express obstacle world position in current robot frame.
        dx_obs_world = self.obstacle_world[0] - new_x
        dy_obs_world = self.obstacle_world[1] - new_y
        new_obs_x =  np.cos(new_theta) * dx_obs_world + np.sin(new_theta) * dy_obs_world
        new_obs_y = -np.sin(new_theta) * dx_obs_world + np.cos(new_theta) * dy_obs_world

        self.obstacle = (new_obs_x, new_obs_y)

        old_distance_to_goal = np.hypot(goal_x, goal_y)
        new_distance_to_goal = np.hypot(new_goal_x, new_goal_y)
        distance_factor = (old_distance_to_goal - new_distance_to_goal) * 10 #max clean 0.1

        angle_to_goal = atan2(new_goal_y, new_goal_x)
        goal_orientation_factor = np.cos(angle_to_goal)
        
        distance_to_obstacle = np.hypot(new_obs_x, new_obs_y)

        terminated = False
        if new_distance_to_goal < 0.1 :
            reward = 10.0 + 5.0 * (1.0 - abs(v)) * (1.0 - abs(omega))
        else:
            reward = -2.0 * new_distance_to_goal + 2.0 * np.exp(-3 * new_distance_to_goal) + 2.0 * goal_orientation_factor + 5.0 * distance_factor
            # reward = (goal_orientation_factor + distance_factor) * 10
            reward -= 3.0 * np.exp(-5.0 * (distance_to_obstacle - self.obstacle_radius)) + 10.0 * np.exp(-10.0 * (distance_to_obstacle - self.obstacle_radius))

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