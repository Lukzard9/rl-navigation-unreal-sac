from math import atan2
import numpy as np
import gymnasium
from gymnasium import spaces


class AckermannSimulator(gymnasium.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(self, dt=0.1, render_mode=None, noise_goal_std=0.3, noise_obstacle_std=0.5,
                 mass=1000.0, drag_coefficient=0.0, friction_coefficient=0.0, lf=1.5, lb=1.5,
                 lw=1.0, max_acc=60.0 / 3.6, max_vel=60.0 / 3.6, max_steering=np.radians(30.0)):
        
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
        
        self.goal = (10.0, 10.0)  # x, y relative to car
        self.abs_goal = np.array([10.0, 10.0], dtype=np.float32) # absolute world frame
        
        self.obstacle = (5.0, 5.0) # x, y relative to car
        self.obstacle_radius = 5.0 
        self.obstacle_speed = np.random.uniform(0.6, 1.0)
        self.obstacle_direction = 1.0
        self.obstacle_max_offset = np.random.uniform(0.6, 0.9)
        self.obstacle_min_offset = np.random.uniform(0.3, 0.5)
        self.obstacle_center_world = np.array([5.0, 5.0], dtype=np.float32)
        self.obstacle_world = np.array([5.0, 5.0], dtype=np.float32)
        self.obstacle_unit_world = np.array([1.0, 0.0], dtype=np.float32)
        self.obstacle_perp_unit_world = np.array([0.0, 1.0], dtype=np.float32)
        self.obstacle_angle = 0.0

        # Actions: [desired_velocity_normalized, steering_angle_normalized]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        
        # Observation: [goal_x, goal_y, obs_x, obs_y] (all relative)
        self.observation_space = spaces.Box( 
            low=np.array([-200, -200, -200, -200]),
            high=np.array([200,  200,  200,  200]),
            dtype=np.float32
        )
        self.max_steps = 1000
        self.current_step = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0

        # Reset the car
        self.car.reset(position=[0.0, 0.0], orientation=0.0, vel=0.0)

        goal_norm = np.random.uniform(90.0, 120.0)
        goal_angle = np.random.uniform(-np.pi, np.pi)
        rx = goal_norm * np.cos(goal_angle)
        ry = goal_norm * np.sin(goal_angle)

        self.abs_goal = np.array([rx, ry], dtype=np.float32)
        self.goal = (rx, ry)
        
        t = np.random.uniform(0.4, 0.6)
        spawn = np.array([t * rx, t * ry], dtype=np.float32)

        self.obstacle_speed = np.random.uniform(0.6, 1.0)
        self.obstacle_direction = 1.0 if np.random.rand() < 0.5 else -1.0
        self.obstacle_max_offset = goal_norm * np.random.uniform(0.1, 0.3)
        self.obstacle_min_offset = self.obstacle_max_offset * np.random.uniform(0.3, 0.7)
        self.obstacle_angle = np.random.uniform(0, 2 * np.pi)

        if goal_norm > 1e-8:
            base_unit = np.array([rx, ry], dtype=np.float32) / goal_norm
            base_perp = np.array([-ry, rx], dtype=np.float32) / goal_norm
        else:
            base_unit = np.array([1.0, 0.0], dtype=np.float32)
            base_perp = np.array([0.0, 1.0], dtype=np.float32)
            
        # Trajectory Center
        orthogonal_offset = np.random.uniform(-0.5, 0.5) * goal_norm * 0.5
        self.obstacle_center_world = spawn + orthogonal_offset * base_perp
        
        # Trajectory Orientation
        ellipse_rotation = np.random.uniform(-np.pi / 4, np.pi / 4)
        c, s = np.cos(ellipse_rotation), np.sin(ellipse_rotation)
        self.obstacle_unit_world = c * base_unit + s * base_perp
        self.obstacle_perp_unit_world = -s * base_unit + c * base_perp

        # Set initial obstacle position correctly on the trajectory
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
        if np.random.rand() < 0.005:
            self.obstacle_direction *= -1.0
            
        # Oscillating Speed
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

        # Express obstacle world position in current car frame.
        dx_obs_world = self.obstacle_world[0] - car_x
        dy_obs_world = self.obstacle_world[1] - car_y
        new_obs_x =  np.cos(yaw) * dx_obs_world + np.sin(yaw) * dy_obs_world
        new_obs_y = -np.sin(yaw) * dx_obs_world + np.cos(yaw) * dy_obs_world

        self.obstacle = (new_obs_x, new_obs_y)
        
        new_distance_to_goal = np.hypot(new_goal_x, new_goal_y)
        
        distance_factor = (old_distance_to_goal - new_distance_to_goal) * 0.2

        angle_to_goal = atan2(new_goal_y, new_goal_x)
        goal_orientation_factor = np.cos(angle_to_goal)
        
        distance_to_obstacle = np.hypot(new_obs_x, new_obs_y)

        terminated = False
        if new_distance_to_goal < 2.0 :
            reward = 10.0 + 5.0 * (1.0 - abs(car_v/self.car.max_vel)) * (1.0 - abs(steering_angle/self.car.max_steering))
        else:
            reward = -2.0 * (new_distance_to_goal / 120.0) + 2.0 * np.exp(-3 * (new_distance_to_goal / 30.0)) + 2.0 * goal_orientation_factor + 5.0 * distance_factor - 1 * abs(action[1])
            reward -= 3.0 * np.exp(-5.0 * ((distance_to_obstacle - self.obstacle_radius) / 30.0)) + 10.0 * np.exp(-10.0 * ((distance_to_obstacle - self.obstacle_radius) / 30.0))
            # print(f"Step: {self.current_step}, Total: {reward:.2f};\n",
            #       f"Reward --> Lin:{-2.0 * (new_distance_to_goal / 120.0):.2f}, Exp: {2.0 * np.exp(-3 * (new_distance_to_goal / 30.0)):.2f}, Orient: {2.0 * goal_orientation_factor:.2f}, Pot: {5.0 * distance_factor:.2f}, Wiggle: {-1 * abs(action[1]):.2f};\n",
            #       f"Penalty --> Exp1: {-3.0 * np.exp(-5.0 * ((distance_to_obstacle - self.obstacle_radius) / 30.0)):.2f}, Exp2: {-10.0 * np.exp(-10.0 * ((distance_to_obstacle - self.obstacle_radius) / 30.0)):.2f}; ",
            #     )

        if distance_to_obstacle < self.obstacle_radius: # collision
            reward -= 1000.0
            terminated = True

        reward = reward / 10.0
        truncated = self.current_step >= self.max_steps
        
        return self._get_observation(), reward, terminated, truncated, self._get_info()

    def _get_observation(self):
        goal_x, goal_y = self.goal
        obs_x, obs_y = self.obstacle

        obs = np.array([goal_x, goal_y, obs_x, obs_y], dtype=np.float32)
        if self.noise_goal_std > 0:
            obs[:2] += np.random.normal(0, self.noise_goal_std, size=2)
        if self.noise_obstacle_std > 0:
            obs[2:4] += np.random.normal(0, self.noise_obstacle_std, size=2)
            
        return obs

    def _get_info(self):
        return {
            "distance_to_goal": np.hypot(self.goal[0], self.goal[1]),
            "angle_to_goal": atan2(self.goal[1], self.goal[0]),
            "distance_to_obstacle": np.hypot(self.obstacle[0], self.obstacle[1])
        }
    
class AckermannCar:
    def __init__(self, mass=1000., drag_coefficient=0.3, friction_coefficient=0.015, lf=1.5, lb=1.5, lw=1.0, dt=0.05, max_acc=4.0, max_vel=36.0, max_steering=np.pi/4):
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
