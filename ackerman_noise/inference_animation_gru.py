import torch
import torch.nn as nn
import numpy as np
import re
import argparse
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle

from torchrl.envs.utils import set_exploration_type, ExplorationType
from torchrl.modules import NormalParamExtractor, TanhNormal, ProbabilisticActor, GRUModule
from tensordict.nn import TensorDictModule, TensorDictSequential
from tensordict import TensorDict

from ackermann_simulator import AckermannSimulator

OBS_DIM = 4  # [goal_x, goal_y, obs_x, obs_y]
ACTION_DIM = 2
HIDDEN_DIM = 256

class FeatureExtractor(nn.Module):
    def __init__(self, obs_dim, hidden_dim=HIDDEN_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )

    def forward(self, obs):
        return self.net(obs)


class ActorHead(nn.Module):
    def __init__(self, hidden_dim=HIDDEN_DIM, action_dim=ACTION_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 2 * action_dim),
            NormalParamExtractor(scale_lb=1e-3)
        )

    def forward(self, features):
        return self.net(features)

actor_module = TensorDictSequential(
    TensorDictModule(
        FeatureExtractor(OBS_DIM, HIDDEN_DIM),
        in_keys=["observation"], out_keys=["actor_features"]
    ),
    GRUModule(
        input_size=HIDDEN_DIM, hidden_size=HIDDEN_DIM,
        in_keys=["actor_features", "recurrent_state_a"],
        out_keys=["actor_features", ("next", "recurrent_state_a")]
    ),
    TensorDictModule(
        ActorHead(HIDDEN_DIM, ACTION_DIM),
        in_keys=["actor_features"], out_keys=["loc", "scale"]
    )
)

actor = ProbabilisticActor(
    module=actor_module,
    in_keys=["loc", "scale"],
    out_keys=["action"],
    distribution_class=TanhNormal,
    default_interaction_type=ExplorationType.RANDOM
)

def remap_legacy_actor_keys(state_dict):
    """Map legacy actor checkpoint keys to current inference model keys."""
    remapped = {}
    for key, value in state_dict.items():
        new_key = key

        new_key = new_key.replace("module.0.module.feature.", "module.0.module.0.module.net.")
        new_key = new_key.replace("module.0.module.gru.", "module.0.module.1.gru.")
        new_key = new_key.replace("module.0.module.head.", "module.0.module.2.module.net.")

        new_key = re.sub(r"\\.gru\\.weight_ih(?!_l0)", ".gru.weight_ih_l0", new_key)
        new_key = re.sub(r"\\.gru\\.weight_hh(?!_l0)", ".gru.weight_hh_l0", new_key)
        new_key = re.sub(r"\\.gru\\.bias_ih(?!_l0)", ".gru.bias_ih_l0", new_key)
        new_key = re.sub(r"\\.gru\\.bias_hh(?!_l0)", ".gru.bias_hh_l0", new_key)

        remapped[new_key] = value
    return remapped

parser = argparse.ArgumentParser(description="Run moving obstacle inference animation.")
parser.add_argument("model", type=int, nargs="?", default=2, choices=list(range(1, 11)),
                    help="Model version to load: 1 (100k), 2 (200k), ..., 10 (1M). Default is 2 (200k).")
args = parser.parse_args()

model_files = {
    1: "ackerman_noise_100000.pth",
    2: "ackerman_noise_200000.pth",
    3: "ackerman_noise_300000.pth",
    4: "ackerman_noise_400000.pth",
    5: "ackerman_noise_500000.pth",
    6: "ackerman_noise_600000.pth",
    7: "ackerman_noise_700000.pth",
    8: "ackerman_noise_800000.pth",
    9: "ackerman_noise_900000.pth",
    10: "ackerman_noise_1000000.pth"
}
model_path = model_files[args.model]

try:
    checkpoint = torch.load(model_path, weights_only=True)
    try:
        actor.load_state_dict(checkpoint)
    except RuntimeError:
        actor.load_state_dict(remap_legacy_actor_keys(checkpoint))
    print(f"Successfully loaded trained weights from '{model_path}'!")
except FileNotFoundError:
    print(f"Error: Could not find '{model_path}'. Did training finish?")
    exit()

base_env = AckermannSimulator()
collision_distance = base_env.obstacle_radius

print("Starting inference episode...")

x_trajectory, y_trajectory, theta_trajectory = [], [], []
goal_world_x, goal_world_y = [], []
obstacle_world_x, obstacle_world_y = [], []
true_goal_world_x, true_goal_world_y = [], []
true_obstacle_world_x, true_obstacle_world_y = [], []
rewards_list, distances_to_goal, distances_to_obstacle, actions_list = [], [], [], []

obs, _ = base_env.reset()
total_reward = 0.0
success = False
crash = False
steps_taken = 0

# Initialize hidden state to zeros (matching TensorDictPrimer shape from training)
rnn_state = torch.zeros(1, 1, HIDDEN_DIM, dtype=torch.float32)

def rel_to_world(robot_x, robot_y, robot_theta, rel_x, rel_y):
    world_x = robot_x + rel_x * np.cos(robot_theta) - rel_y * np.sin(robot_theta)
    world_y = robot_y + rel_x * np.sin(robot_theta) + rel_y * np.cos(robot_theta)
    return world_x, world_y

x0, y0 = base_env.car.position
theta0 = base_env.car.orientation
# Unpack the 4 observations
goal_rel_x0, goal_rel_y0, obs_rel_x0, obs_rel_y0 = obs
g0x, g0y = rel_to_world(x0, y0, theta0, goal_rel_x0, goal_rel_y0)
o0x, o0y = rel_to_world(x0, y0, theta0, obs_rel_x0, obs_rel_y0)

true_g0x, true_g0y = rel_to_world(x0, y0, theta0, base_env.goal[0], base_env.goal[1])
true_o0x, true_o0y = base_env.obstacle_world[0], base_env.obstacle_world[1]

x_trajectory.append(x0)
y_trajectory.append(y0)
theta_trajectory.append(theta0)
goal_world_x.append(g0x)
goal_world_y.append(g0y)
obstacle_world_x.append(o0x)
obstacle_world_y.append(o0y)
true_goal_world_x.append(true_g0x)
true_goal_world_y.append(true_g0y)
true_obstacle_world_x.append(true_o0x)
true_obstacle_world_y.append(true_o0y)

with set_exploration_type(ExplorationType.DETERMINISTIC), torch.no_grad():
    for step in range(1000):
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        is_init = torch.tensor([[step == 0]], dtype=torch.bool)
        
        # Pass both observation and the hidden state into the TensorDict
        actor_input = TensorDict({
            "observation": obs_tensor,
            "recurrent_state_a": rnn_state,
            "is_init": is_init
        }, batch_size=[1])
        
        actor_output = actor(actor_input)
        action = actor_output["action"].squeeze(0).numpy()
        
        # Extract the next hidden state to use in the next loop iteration
        rnn_state = actor_output[("next", "recurrent_state_a")]
        
        obs, reward, terminated, truncated, info = base_env.step(action)
        
        x, y = base_env.car.position
        theta = base_env.car.orientation
        # Unpack the 4 observations
        goal_rel_x, goal_rel_y, obs_rel_x, obs_rel_y = obs
        
        goal_x_world, goal_y_world = rel_to_world(x, y, theta, goal_rel_x, goal_rel_y)
        obs_x_world, obs_y_world = rel_to_world(x, y, theta, obs_rel_x, obs_rel_y)

        true_goal_world_x.append(rel_to_world(x, y, theta, base_env.goal[0], base_env.goal[1])[0])
        true_goal_world_y.append(rel_to_world(x, y, theta, base_env.goal[0], base_env.goal[1])[1])
        true_obstacle_world_x.append(base_env.obstacle_world[0])
        true_obstacle_world_y.append(base_env.obstacle_world[1])

        x_trajectory.append(x)
        y_trajectory.append(y)
        theta_trajectory.append(theta)
        goal_world_x.append(goal_x_world)
        goal_world_y.append(goal_y_world)
        obstacle_world_x.append(obs_x_world)
        obstacle_world_y.append(obs_y_world)

        rewards_list.append(reward)
        distances_to_goal.append(info["distance_to_goal"])
        distances_to_obstacle.append(info["distance_to_obstacle"])
        actions_list.append(action)
        
        total_reward += reward
        steps_taken += 1
        
        if terminated:
            if info["distance_to_obstacle"] < collision_distance:
                crash = True
            else:
                success = True
            break
        if truncated:
            break

# Fallback success criterion for non-terminated episodes.
min_distance = np.min(distances_to_goal) if distances_to_goal else np.inf
if not crash and min_distance < 0.1:
    success = True

if crash:
    outcome = "CRASH (FAILURE)"
elif success:
    outcome = "SUCCESS"
else:
    outcome = "TIMEOUT/FAILURE"

goal_x = goal_world_x[-1]
goal_y = goal_world_y[-1]

print(f"Episode finished in {steps_taken} steps.")
print(f"Total Reward: {total_reward:.2f}")
print(f"Outcome: {outcome}")
print(f"Goal Reached: {success}")
print(f"Crash: {crash}")
print(f"Minimum distance to goal: {min_distance:.3f}")

# Create animation
fig, ax = plt.subplots(figsize=(10, 10))

# Set up the plot limits
margin = 8  # Increased margin to zoom out
all_x = x_trajectory + goal_world_x + obstacle_world_x + true_goal_world_x + true_obstacle_world_x
all_y = y_trajectory + goal_world_y + obstacle_world_y + true_goal_world_y + true_obstacle_world_y
x_min, x_max = min(all_x) - margin, max(all_x) + margin
y_min, y_max = min(all_y) - margin, max(all_y) + margin
ax.set_xlim(x_min, x_max)
ax.set_ylim(y_min, y_max)
ax.set_aspect('equal')
ax.grid(True, linestyle="--", alpha=0.7)
ax.axhline(0, color='black', linewidth=0.5, alpha=0.5)
ax.axvline(0, color='black', linewidth=0.5, alpha=0.5)
ax.set_xlabel("X Coordinate (meters)")
ax.set_ylabel("Y Coordinate (meters)")

# Plot static elements
ax.scatter(0, 0, color="green", s=100, label="Start (0,0)", zorder=5)

true_goal_scatter = ax.scatter(
    true_goal_world_x[0],
    true_goal_world_y[0],
    color="red",
    s=200,
    marker="*",
    label="True Goal",
    zorder=4,
    alpha=1.0
)

goal_scatter = ax.scatter(
    goal_x,
    goal_y,
    color="red",
    s=200,
    marker="*",
    label="Estimated Goal",
    zorder=5,
    alpha=0.4
)

true_obstacle_scatter = ax.scatter(
    true_obstacle_world_x[0],
    true_obstacle_world_y[0],
    color="black",
    s=90,
    label="True Obstacle center",
    zorder=4,
    alpha=1.0
)

obstacle_scatter = ax.scatter(
    obstacle_world_x[0],
    obstacle_world_y[0],
    color="black",
    s=90,
    label="Estimated Obstacle center",
    zorder=5,
    alpha=0.4
)

# Add success radius circle
true_goal_radius = Circle((true_goal_world_x[0], true_goal_world_y[0]), 1.0, color='red', alpha=0.1)
ax.add_patch(true_goal_radius)

goal_radius = Circle((goal_x, goal_y), 1.0, color='red', alpha=0.2)
ax.add_patch(goal_radius)

# Add collision boundary (termination when robot center enters this circle).
true_obstacle_radius = Circle((true_obstacle_world_x[0], true_obstacle_world_y[0]), collision_distance, color='black', alpha=0.1)
ax.add_patch(true_obstacle_radius)

obstacle_radius = Circle((obstacle_world_x[0], obstacle_world_y[0]), collision_distance, color='black', alpha=0.15)
ax.add_patch(obstacle_radius)

# Line for trajectory
line, = ax.plot([], [], label="Car Path", color="blue", linewidth=2)

# Lists for car rectangle boundaries, front wheels, collision point and front indicator
car_rect = None
left_wheel = None
right_wheel = None
collision_pt_scatter = None
front_indicator = None

# Title and text
title = ax.set_title("")
info_text = ax.text(0.02, 0.98, "", transform=ax.transAxes, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

ax.legend(loc='best')

def update(frame):
    global car_rect, left_wheel, right_wheel, collision_pt_scatter, front_indicator
    
    # Update trajectory line
    line.set_data(x_trajectory[:frame+1], y_trajectory[:frame+1])

    # Update moving obstacle center and collision boundary
    obstacle_scatter.set_offsets([[obstacle_world_x[frame], obstacle_world_y[frame]]])
    obstacle_radius.set_center((obstacle_world_x[frame], obstacle_world_y[frame]))
    
    true_obstacle_scatter.set_offsets([[true_obstacle_world_x[frame], true_obstacle_world_y[frame]]])
    true_obstacle_radius.set_center((true_obstacle_world_x[frame], true_obstacle_world_y[frame]))

    goal_scatter.set_offsets([[goal_world_x[frame], goal_world_y[frame]]])
    goal_radius.set_center((goal_world_x[frame], goal_world_y[frame]))

    true_goal_scatter.set_offsets([[true_goal_world_x[frame], true_goal_world_y[frame]]])
    true_goal_radius.set_center((true_goal_world_x[frame], true_goal_world_y[frame]))
    
    # Update car rect and wheels to show steering
    if car_rect:
        car_rect.remove()
    if left_wheel:
        left_wheel.remove()
    if right_wheel:
        right_wheel.remove()
    if collision_pt_scatter:
        collision_pt_scatter.remove()
    if front_indicator:
        front_indicator.remove()
        
    width = 2.0  # arbitrary visual width of car
    length = 4.0 # visual length
    
    car_x = x_trajectory[frame]
    car_y = y_trajectory[frame]
    car_yaw = theta_trajectory[frame]
    
    # Compute corner positions based on center and yaw
    dx = length/2
    dy = width/2
    corners = np.array([
        [-dx, -dy],
        [dx, -dy],
        [dx, dy],
        [-dx, dy]
    ])
    
    rot_mat = np.array([
        [np.cos(car_yaw), -np.sin(car_yaw)],
        [np.sin(car_yaw), np.cos(car_yaw)]
    ])
    
    rot_corners = np.dot(corners, rot_mat.T)
    rot_corners[:, 0] += car_x
    rot_corners[:, 1] += car_y
    
    # Draw body (transparent because only its center causes collisions)
    car_rect = plt.Polygon((rot_corners), closed=True, fc='orange', ec='black', alpha=0.3, zorder=5)
    ax.add_patch(car_rect)

    # Indicate the front of the car
    front_center = np.array([car_x + dx * np.cos(car_yaw), car_y + dx * np.sin(car_yaw)])
    front_indicator, = ax.plot([car_x, front_center[0]], [car_y, front_center[1]], color='yellow', linewidth=3, zorder=6)
    
    # Highlight the point that makes collisions (the center position)
    collision_pt_scatter = ax.scatter([car_x], [car_y], color='blue', s=80, marker='o', zorder=7)

    # Plot front wheels showing steering action
    action_idx = max(0, frame - 1)
    if action_idx < len(actions_list):
        steering_norm = actions_list[action_idx][1]
    else:
        steering_norm = 0.0
    steering_angle = steering_norm * base_env.car.max_steering
    
    wheel_l = 0.8
    wheel_w = 0.3
    
    wheel_corners = np.array([
        [-wheel_l/2, -wheel_w/2],
        [wheel_l/2, -wheel_w/2],
        [wheel_l/2, wheel_w/2],
        [-wheel_l/2, wheel_w/2]
    ])
    
    # Steer rot matrix
    steer_mat = np.array([
        [np.cos(steering_angle), -np.sin(steering_angle)],
        [np.sin(steering_angle), np.cos(steering_angle)]
    ])
    
    steered_corners = np.dot(wheel_corners, steer_mat.T)
    
    # Offset wheels relative to car body center
    car_dx = (length/2) * 0.8 # slightly behind the snout
    car_dy = (width/2) + wheel_w/2
    
    fl_pos = np.array([car_dx, car_dy])
    fr_pos = np.array([car_dx, -car_dy])
    
    fl_rot_pos = np.dot(fl_pos, rot_mat.T) + np.array([car_x, car_y])
    fr_rot_pos = np.dot(fr_pos, rot_mat.T) + np.array([car_x, car_y])
    
    fl_world_corners = np.dot(steered_corners, rot_mat.T) + fl_rot_pos
    fr_world_corners = np.dot(steered_corners, rot_mat.T) + fr_rot_pos
    
    left_wheel = plt.Polygon((fl_world_corners), closed=True, fc='black', ec='black', alpha=0.5, zorder=6)
    right_wheel = plt.Polygon((fr_world_corners), closed=True, fc='black', ec='black', alpha=0.5, zorder=6)
    
    ax.add_patch(left_wheel)
    ax.add_patch(right_wheel)

    # Update info text
    metric_idx = max(0, frame - 1)
    current_distance = distances_to_goal[metric_idx] if metric_idx < len(distances_to_goal) else 0.0
    current_obstacle_distance = distances_to_obstacle[metric_idx] if metric_idx < len(distances_to_obstacle) else 0.0
    current_reward = rewards_list[metric_idx] if metric_idx < len(rewards_list) else 0.0
    current_v = actions_list[metric_idx][0] if metric_idx < len(actions_list) else 0.0
    current_omega = actions_list[metric_idx][1] if metric_idx < len(actions_list) else 0.0
    info_text.set_text(
        f"Step: {frame}\n"
        f"Outcome: {outcome}\n"
        f"Distance to Goal: {current_distance:.3f} m\n"
        f"Distance to Obstacle: {current_obstacle_distance:.3f} m\n"
        f"Reward: {current_reward:.3f}\n"
        f"Velocity : {current_v:.3f}\n"
        f"Steering angle: {current_omega:.3f}"
    )
    
    # Update title
    title.set_text(f"Ackermann Navigation with Obstacle - Step {frame}/{len(x_trajectory)-1}")
    
    return line, car_rect, left_wheel, right_wheel, collision_pt_scatter, front_indicator, obstacle_scatter, obstacle_radius, info_text, title, true_obstacle_scatter, true_obstacle_radius, goal_scatter, goal_radius, true_goal_scatter, true_goal_radius

# Create animation
num_frames = len(x_trajectory)
ani = animation.FuncAnimation(fig, update, frames=num_frames, interval=80, 
                             blit=False, repeat=True)

plt.tight_layout()
plt.show()
