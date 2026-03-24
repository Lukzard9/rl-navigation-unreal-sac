import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle

from torchrl.envs.utils import set_exploration_type, ExplorationType
from torchrl.modules import NormalParamExtractor, TanhNormal, ProbabilisticActor
from tensordict.nn import TensorDictModule
from tensordict import TensorDict

from uni_simulator import UnicycleSimulator

OBS_DIM = 4  # [goal_x, goal_y, obs_x, obs_y]
ACTION_DIM = 2
HIDDEN_DIM = 128

class ActorNetwork(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.feature = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, hidden_dim)
        )
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 2 * action_dim),
            NormalParamExtractor() 
        )

    def forward(self, obs, rnn_state):
        is_unbatched = obs.dim() == 1
        if is_unbatched:
            obs = obs.unsqueeze(0)
            rnn_state = rnn_state.unsqueeze(0)
            
        feat = self.feature(obs)
        next_rnn_state = self.gru(feat, rnn_state)
        loc, scale = self.head(next_rnn_state)
        
        if is_unbatched:
            loc = loc.squeeze(0)
            scale = scale.squeeze(0)
            next_rnn_state = next_rnn_state.squeeze(0)
            
        return loc, scale, next_rnn_state

actor_module = TensorDictModule(
    ActorNetwork(obs_dim=OBS_DIM, action_dim=ACTION_DIM, hidden_dim=HIDDEN_DIM),
    in_keys=["observation", "recurrent_state_a"],
    out_keys=["loc", "scale", ("next", "recurrent_state_a")]
)

actor = ProbabilisticActor(
    module=actor_module,
    in_keys=["loc", "scale"],
    out_keys=["action"],
    distribution_class=TanhNormal,
    default_interaction_type=ExplorationType.RANDOM
)

try:
    # Make sure this matches the filename saved in training.py
    actor.load_state_dict(torch.load("moving_obstacle_gru.pth", weights_only=True))
    print("Successfully loaded trained weights!")
except FileNotFoundError:
    print("Error: Could not find 'moving_obstacle_gru.pth'. Did training finish?")
    exit()

base_env = UnicycleSimulator()
collision_distance = base_env.obstacle_radius

print("Starting inference episode...")

x_trajectory, y_trajectory, theta_trajectory = [], [], []
goal_world_x, goal_world_y = [], []
obstacle_world_x, obstacle_world_y = [], []
rewards_list, distances_to_goal, distances_to_obstacle, actions_list = [], [], [], []

obs, _ = base_env.reset()
total_reward = 0.0
success = False
crash = False
steps_taken = 0

# Initialize hidden state to zeros (matching the primer from training)
rnn_state = torch.zeros(1, HIDDEN_DIM, dtype=torch.float32)

def rel_to_world(robot_x, robot_y, robot_theta, rel_x, rel_y):
    world_x = robot_x + rel_x * np.cos(robot_theta) - rel_y * np.sin(robot_theta)
    world_y = robot_y + rel_x * np.sin(robot_theta) + rel_y * np.cos(robot_theta)
    return world_x, world_y

x0, y0, theta0 = base_env.state
# Unpack the 4 observations
goal_rel_x0, goal_rel_y0, obs_rel_x0, obs_rel_y0 = obs
g0x, g0y = rel_to_world(x0, y0, theta0, goal_rel_x0, goal_rel_y0)
o0x, o0y = rel_to_world(x0, y0, theta0, obs_rel_x0, obs_rel_y0)

x_trajectory.append(x0)
y_trajectory.append(y0)
theta_trajectory.append(theta0)
goal_world_x.append(g0x)
goal_world_y.append(g0y)
obstacle_world_x.append(o0x)
obstacle_world_y.append(o0y)

with set_exploration_type(ExplorationType.DETERMINISTIC), torch.no_grad():
    for step in range(1000):
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        
        # Pass both observation and the hidden state into the TensorDict
        actor_input = TensorDict({
            "observation": obs_tensor,
            "recurrent_state_a": rnn_state
        }, batch_size=[1])
        
        actor_output = actor(actor_input)
        action = actor_output["action"].squeeze(0).numpy()
        
        # Extract the next hidden state to use in the next loop iteration
        rnn_state = actor_output[("next", "recurrent_state_a")]
        
        obs, reward, terminated, truncated, info = base_env.step(action)
        
        x, y, theta = base_env.state
        # Unpack the 4 observations
        goal_rel_x, goal_rel_y, obs_rel_x, obs_rel_y = obs
        
        goal_x_world, goal_y_world = rel_to_world(x, y, theta, goal_rel_x, goal_rel_y)
        obs_x_world, obs_y_world = rel_to_world(x, y, theta, obs_rel_x, obs_rel_y)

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
            crash = True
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
margin = 2
all_x = x_trajectory + goal_world_x + obstacle_world_x
all_y = y_trajectory + goal_world_y + obstacle_world_y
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
ax.scatter(goal_x, goal_y, color="red", s=200, marker="*", label=f"Goal ({goal_x:.2f}, {goal_y:.2f})", zorder=5)
obstacle_scatter = ax.scatter(
    obstacle_world_x[0],
    obstacle_world_y[0],
    color="black",
    s=90,
    label="Moving obstacle center",
    zorder=5,
)

# Add success radius circle
goal_radius = Circle((goal_x, goal_y), 0.1, color='red', alpha=0.2)
ax.add_patch(goal_radius)

# Add collision boundary (termination when robot center enters this circle).
obstacle_radius = Circle((obstacle_world_x[0], obstacle_world_y[0]), collision_distance, color='black', alpha=0.15)
ax.add_patch(obstacle_radius)

# Line for trajectory
line, = ax.plot([], [], label="Unicycle Path", color="blue", linewidth=2)

# Scatter for current position
position_scatter = ax.scatter([], [], color="orange", s=100, zorder=5)

# Arrow for unicycle orientation
arrow = None

# Title and text
title = ax.set_title("")
info_text = ax.text(0.02, 0.98, "", transform=ax.transAxes, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

ax.legend(loc='best')

def update(frame):
    global arrow
    
    # Update trajectory line
    line.set_data(x_trajectory[:frame+1], y_trajectory[:frame+1])
    
    # Update position scatter
    if frame >= 0:
        position_scatter.set_offsets([[x_trajectory[frame], y_trajectory[frame]]])

    # Update moving obstacle center and collision boundary
    obstacle_scatter.set_offsets([[obstacle_world_x[frame], obstacle_world_y[frame]]])
    obstacle_radius.set_center((obstacle_world_x[frame], obstacle_world_y[frame]))
    
    # Update arrow for orientation
    if arrow:
        arrow.remove()
    
    arrow_length = 0.3
    dx = arrow_length * np.cos(theta_trajectory[frame])
    dy = arrow_length * np.sin(theta_trajectory[frame])
    arrow = ax.arrow(x_trajectory[frame], y_trajectory[frame], dx, dy, 
                     head_width=0.15, head_length=0.1, fc='orange', ec='orange', zorder=6)
    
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
        f"Linear Velocity v: {current_v:.3f}\n"
        f"Angular Velocity w: {current_omega:.3f}"
    )
    
    # Update title
    title.set_text(f"Unicycle Navigation with Obstacle - Step {frame}/{len(x_trajectory)-1}")
    
    return line, position_scatter, obstacle_scatter, obstacle_radius, arrow, info_text, title

# Create animation
num_frames = len(x_trajectory)
ani = animation.FuncAnimation(fig, update, frames=num_frames, interval=50, 
                             blit=False, repeat=True)

plt.tight_layout()
plt.show()
