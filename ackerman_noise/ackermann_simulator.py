from math import atan2
import numpy as np
import gymnasium
from gymnasium import spaces


class AckermannSimulator(gymnasium.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(self, dt=0.1, render_mode=None, noise_goal_std=0.2, noise_obstacle_std=0.5,
                 mass=3.0, drag_coefficient=0.0, friction_coefficient=0.0, lf=1.5, lb=1.5,
                 lw=1.0, max_acc=10.0, max_vel=15.0, max_steering=np.radians(30.0)):
        
        # Mass of the car (kg), affects inertia and acceleration
        # Aerodynamic drag coefficient, resists motion quadratically with velocity
        # Rolling resistance coefficient, resists motion proportionally to mass
        # Distance from the center of gravity to the front axle (m)
        # Distance from the center of gravity to the rear axle (m)
        # Track width (width between left and right wheels) (m)
        # Maximum acceleration capability (m/s^2)
        # Maximum velocity (m/s)
        # Maximum steering angle (radians)

        super().__init__()
        self.render_mode = render_mode
        self.dt = dt
        self.noise_goal_std = noise_goal_std
        self.noise_obstacle_std = noise_obstacle_std
        
        # Initialize the Ackermann car model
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
        
        self.goal = (100.0, 100.0)  # x, y relative to car
        self.abs_goal = np.array([100.0, 100.0], dtype=np.float32) # absolute world frame
        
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

        # Actions: [desired_velocity_normalized, steering_angle_normalized]
        self.action_space = spaces.Box(low=np.float32(-1.0), high=np.float32(1.0), shape=(2,), dtype=np.float32)
        
        # Observation: [goal_x, goal_y, obs1_x, obs1_y, obs2_x, obs2_y, obs3_x, obs3_y] (all relative)
        self.observation_space = spaces.Box( 
            low=np.array([-2000.0] * 8, dtype=np.float32),
            high=np.array([2000.0] * 8, dtype=np.float32),
            dtype=np.float32
        )
        self.max_steps = 500
        self.current_step = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0

        # Reset the car
        self.car.reset(position=[0.0, 0.0], orientation=0.0, vel=0.0)

        distance = np.random.uniform(50.0, 65.0)
        angle = np.random.uniform(0.0, 2.0 * np.pi)
        rx = distance * np.cos(angle)
        ry = distance * np.sin(angle)

        goal_norm = np.hypot(rx, ry)

        self.abs_goal = np.array([rx, ry], dtype=np.float32)
        self.goal = (rx, ry)
        
        t_ranges = [(0.25, 0.3), (0.4, 0.5), (0.5, 0.65)]
        for i in range(self.num_obstacles):
            t = np.random.uniform(*t_ranges[i])
            spawn = np.array([t * rx, t * ry], dtype=np.float32)

            self.obstacle_speed[i] = np.random.uniform(0.6, 0.8)
            self.obstacle_direction[i] = 1.0 if np.random.rand() < 0.5 else -1.0
            self.obstacle_max_offset[i] = goal_norm * np.random.uniform(0.35, 0.55)
            self.obstacle_min_offset[i] = self.obstacle_max_offset[i] * np.random.uniform(0.05, 0.15)
            self.obstacle_angle[i] = np.random.uniform(0, 2 * np.pi)

            if goal_norm > 1e-8:
                base_unit = np.array([rx, ry], dtype=np.float32) / goal_norm
                base_perp = np.array([-ry, rx], dtype=np.float32) / goal_norm
            else:
                base_unit = np.array([1.0, 0.0], dtype=np.float32)
                base_perp = np.array([0.0, 1.0], dtype=np.float32)
                
            # Trajectory Center
            orthogonal_offset = np.random.uniform(-1.0, 1.0) * goal_norm * 0.25
            self.obstacle_center_world[i] = spawn + orthogonal_offset * base_perp
            
            # Trajectory Orientation
            ellipse_rotation = np.random.uniform(-np.pi / 8, np.pi / 8)
            c, s = np.cos(ellipse_rotation), np.sin(ellipse_rotation)
            self.obstacle_unit_world[i] = c * base_unit + s * base_perp
            self.obstacle_perp_unit_world[i] = -s * base_unit + c * base_perp

            # Set initial obstacle position correctly on the trajectory
            self.trajectory_type[i] = np.random.choice(["ellipse", "line", "sine"])
            
            if self.trajectory_type[i] == "ellipse":
                self.obstacle_world[i] = self.obstacle_center_world[i] + (
                    self.obstacle_max_offset[i] * np.cos(self.obstacle_angle[i]) * self.obstacle_perp_unit_world[i] +
                    self.obstacle_min_offset[i] * np.sin(self.obstacle_angle[i]) * self.obstacle_unit_world[i]
                )
            elif self.trajectory_type[i] == "line":
                self.line_direction[i] = self.obstacle_perp_unit_world[i] * (1 if np.random.rand() < 0.5 else -1)
                self.obstacle_world[i] = self.obstacle_center_world[i] + self.obstacle_max_offset[i] * np.sin(self.obstacle_angle[i]) * self.line_direction[i]
            else: # sine
                self.sine_amplitude[i] = self.obstacle_min_offset[i] * 1.5
                self.line_direction[i] = self.obstacle_perp_unit_world[i] * (1 if np.random.rand() < 0.5 else -1)
                self.sine_direction[i] = self.obstacle_unit_world[i]
                self.obstacle_world[i] = self.obstacle_center_world[i] + self.obstacle_max_offset[i] * np.sin(self.obstacle_angle[i]) * self.line_direction[i] + self.sine_amplitude[i] * np.cos(self.obstacle_angle[i] * 2.0) * self.sine_direction[i]
                
            self.obstacles[i] = self.obstacle_world[i]

        return self._get_observation(), {}

    def step(self, action):
        self.current_step += 1
        
        old_distance_to_goal = np.hypot(self.goal[0], self.goal[1])

        # Map normalized action [-1, 1] to physical bounds
        desired_velocity = action[0] * self.car.max_vel
        steering_angle = action[1] * self.car.max_steering
        
        # Move the car using Ackermann kinematics
        pose, yaw = self.car.move(desired_velocity, steering_angle)
        car_x, car_y = pose
        car_v = self.car.velocity
        
        # Transform goal into car's local Cartesian frame
        dx_goal = self.abs_goal[0] - car_x
        dy_goal = self.abs_goal[1] - car_y
        new_goal_x =  np.cos(yaw) * dx_goal + np.sin(yaw) * dy_goal
        new_goal_y = -np.sin(yaw) * dx_goal + np.cos(yaw) * dy_goal
        self.goal = (new_goal_x, new_goal_y)

        # Direction Changes
        for i in range(self.num_obstacles):
            if np.random.rand() < 0.005:
                self.obstacle_direction[i] *= -1.0
                
            # Oscillating Speed
            current_speed = self.obstacle_speed[i] * (1.0 + 0.5 * np.sin(self.current_step * self.dt))

            # Move obstacle in world frame along its trajectory.
            self.obstacle_angle[i] += self.obstacle_direction[i] * current_speed * self.dt
            if self.trajectory_type[i] == "ellipse":
                self.obstacle_world[i] = self.obstacle_center_world[i] + (
                    self.obstacle_max_offset[i] * np.cos(self.obstacle_angle[i]) * self.obstacle_perp_unit_world[i] +
                    self.obstacle_min_offset[i] * np.sin(self.obstacle_angle[i]) * self.obstacle_unit_world[i]
                )
            elif self.trajectory_type[i] == "line":
                self.obstacle_world[i] = self.obstacle_center_world[i] + self.obstacle_max_offset[i] * np.sin(self.obstacle_angle[i]) * self.line_direction[i]
            else: # sine
                self.obstacle_world[i] = self.obstacle_center_world[i] + self.obstacle_max_offset[i] * np.sin(self.obstacle_angle[i]) * self.line_direction[i] + self.sine_amplitude[i] * np.cos(self.obstacle_angle[i] * 2.0) * self.sine_direction[i]

            # Express obstacle world position in current car frame.
            dx_obs_world = self.obstacle_world[i][0] - car_x
            dy_obs_world = self.obstacle_world[i][1] - car_y
            new_obs_x =  np.cos(yaw) * dx_obs_world + np.sin(yaw) * dy_obs_world
            new_obs_y = -np.sin(yaw) * dx_obs_world + np.cos(yaw) * dy_obs_world

            self.obstacles[i] = [new_obs_x, new_obs_y]

        # Array of distances to all 3 obstacles
        distances_to_obstacles = np.linalg.norm(self.obstacles, axis=1)
        
        new_distance_to_goal = np.hypot(new_goal_x, new_goal_y)
        distance_factor = (old_distance_to_goal - new_distance_to_goal) * 0.2

        angle_to_goal = atan2(new_goal_y, new_goal_x)
        goal_orientation_factor = np.cos(angle_to_goal)
        
        # Pre-calculate components for clean debugging
        goal_lin = -0.0 * (new_distance_to_goal / 10.0)
        goal_exp = 2.0 * np.exp(-3.0 * (new_distance_to_goal / 10.0))
        orient_r = 1.0 * goal_orientation_factor
        pot_r = 5.0 * distance_factor
        
        # Calculate obstacle penalties as arrays so we can index them for the print statement
        obs_exp1 = 1.5 * np.exp(-3.0 * ((distances_to_obstacles - self.obstacle_radius) / 10.0))
        obs_exp2 = 5.0 * np.exp(-10.0 * ((distances_to_obstacles - self.obstacle_radius) / 10.0))
        obstacle_penalties = obs_exp1 + obs_exp2

        terminated = False
        if new_distance_to_goal < self.goal_radius:
            base_win = 10.0 + 10.0 * (1.0 - abs(car_v) / self.car.max_vel)
            stop_bonus = 100.0 if abs(car_v) <= 1.0 else 0.0
            reward = base_win + stop_bonus
            terminated = True
            print(f"\n[STEP {self.current_step}] GOAL REACHED!")
            print(f"Total Reward: {reward:.3f} | Base Win: {base_win:.3f} | Stop Bonus: {stop_bonus:.3f}")
            
        else:
            reward = goal_lin + goal_exp + orient_r + pot_r - np.sum(obstacle_penalties)
            print(f"\n[STEP {self.current_step}] | Total Reward: {reward:.3f}")
            print(f"  --> Goal Rewards | Lin: {goal_lin:>6.3f} | Exp: {goal_exp:>6.3f} | Orient: {orient_r:>6.3f} | Pot: {pot_r:>6.3f}")
            print(f"  --> Obs 1 Pen    | Dist: {distances_to_obstacles[0]:>5.2f}m | Exp1 (e-3.0): -{obs_exp1[0]:.3f} | Exp2 (e-10.0): -{obs_exp2[0]:.3f} | Total: -{obstacle_penalties[0]:.3f}")
            print(f"  --> Obs 2 Pen    | Dist: {distances_to_obstacles[1]:>5.2f}m | Exp1 (e-3.0): -{obs_exp1[1]:.3f} | Exp2 (e-10.0): -{obs_exp2[1]:.3f} | Total: -{obstacle_penalties[1]:.3f}")
            print(f"  --> Obs 3 Pen    | Dist: {distances_to_obstacles[2]:>5.2f}m | Exp1 (e-3.0): -{obs_exp1[2]:.3f} | Exp2 (e-10.0): -{obs_exp2[2]:.3f} | Total: -{obstacle_penalties[2]:.3f}")

        if np.any(distances_to_obstacles < self.obstacle_radius): 
            reward -= 100.0
            terminated = True
            print(f"!!! COLLISION DETECTED !!! Penalty applied. New Total Reward: {reward:.3f}")

        truncated = self.current_step >= self.max_steps

        return self._get_observation(), reward, terminated, truncated, self._get_info()

    def _get_observation(self):
        obs = np.zeros(8, dtype=np.float32)
        obs[0], obs[1] = self.goal
        obs[2:8] = self.obstacles.flatten()

        if self.noise_goal_std > 0:
            obs[:2] += np.random.normal(0, self.noise_goal_std, size=2)
        if self.noise_obstacle_std > 0:
            obs[2:8] += np.random.normal(0, self.noise_obstacle_std, size=6)
            
        return obs

    def _get_info(self):
        return {
            "distance_to_goal": np.hypot(self.goal[0], self.goal[1]),
            "angle_to_goal": atan2(self.goal[1], self.goal[0]),
            # Return the minimum distance so your inference script logging works cleanly
            "distance_to_obstacle": np.linalg.norm(self.obstacles, axis=1).min()
        }
    
class AckermannCar:
    def __init__(self, mass=3.0, drag_coefficient=0.01, friction_coefficient=0.015, lf=1.5, lb=1.5, lw=1.0, dt=0.05, max_acc=10.0, max_vel=15.0, max_steering=np.pi/4):
        """
        Initialize car parameters.
        """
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

        # State variables
        self.position = np.array([0.0, 0.0, 0.0])  # x, y
        self.orientation = 0.0  # Yaw

        # Velocity and acceleration
        self.velocity = 0.0
        self.acceleration = max_acc

    def set_acc(self, acc):
        self.acceleration = acc

    def move(self, desired_velocity, steering_angle, degrees=False, kmh=False):
        """
        Update car's state based on desired velocity and steering angle.
        """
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
        # Calculate heading of the vehicle.
        beta = np.arctan(self.lb * np.tan(steering_angle) / (self.lb + self.lf))
        self.orientation += self.velocity * self.dt * np.cos(beta) * np.tan(steering_angle) / (self.lb + self.lf)
        self.orientation = np.fmod(self.orientation, 2 * np.pi)

        # Calculate vehicles's position.
        self.position[0] += self.velocity * self.dt * np.cos(beta + self.orientation)
        self.position[1] += self.velocity * self.dt * np.sin(beta + self.orientation)

        # Return the updated position and orientation
        return self.position, self.orientation

    def reset(self, position, orientation, vel=0.0):
        """
        Reset car's position and orientation.
        """
        self.position = np.array(position, dtype=float)
        self.orientation = np.fmod(orientation, 2 * np.pi)
        self.velocity = vel