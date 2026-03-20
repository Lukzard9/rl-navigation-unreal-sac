import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle, FancyArrow

from torchrl.envs import GymWrapper
from torchrl.envs.utils import set_exploration_type, ExplorationType
from torchrl.modules import NormalParamExtractor, TanhNormal, ProbabilisticActor
from tensordict.nn import TensorDictModule
from tensordict import TensorDict

from uni_simulator import UnicycleSimulator

class ActorNetwork(nn.Module):
    def __init__(self, obs_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 2 * action_dim),
            NormalParamExtractor()
        )
    def forward(self, x):
        return self.net(x)

OBS_DIM = 2  # [goal_x, goal_y]
ACTION_DIM = 2

actor_module = TensorDictModule(
    ActorNetwork(obs_dim=OBS_DIM, action_dim=ACTION_DIM),
    in_keys=["observation"],
    out_keys=["loc", "scale"]
)

actor = ProbabilisticActor(
    module=actor_module,
    in_keys=["loc", "scale"],
    out_keys=["action"],
    distribution_class=TanhNormal,
    default_interaction_type=ExplorationType.RANDOM
)

try:
    actor.load_state_dict(torch.load("goal_only.pth", weights_only=True))
    print("Successfully loaded trained weights!")
except FileNotFoundError:
    print("Error: Could not find 'goal_only.pth'. Did training finish?")
    exit()

base_env = UnicycleSimulator()
env = GymWrapper(base_env)

print("Starting inference episode...")

x_trajectory = [0.0]
y_trajectory = [0.0]
theta_trajectory = [0.0]
rewards_list = []
distances_to_goal = []
actions_list = []  # Store linear velocities and angular velocities

obs, _ = base_env.reset()
total_reward = 0.0
success = False
steps_taken = 0

with set_exploration_type(ExplorationType.DETERMINISTIC), torch.no_grad():
    for step in range(1000):
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        
        actor_input = TensorDict({"observation": obs_tensor}, batch_size=[1])
        actor_output = actor(actor_input)
        action = actor_output["action"].squeeze(0).numpy()
        
        obs, reward, terminated, truncated, info = base_env.step(action)
        
        x, y, theta = base_env.state
        x_trajectory.append(x)
        y_trajectory.append(y)
        theta_trajectory.append(theta)
        rewards_list.append(reward)
        distances_to_goal.append(info["distance_to_goal"])
        actions_list.append(action)  # Store action (v, omega)
        
        total_reward += reward
        steps_taken += 1
        
        if truncated:
            break

# Check minimum distance to goal across entire episode to determine success
distance_history = distances_to_goal
min_distance = np.min(distance_history)
if min_distance < 0.1:
    success = True

x_final, y_final, theta_final = base_env.state
goal_x_rel, goal_y_rel = base_env.goal

goal_x = x_final + goal_x_rel * np.cos(theta_final) - goal_y_rel * np.sin(theta_final)
goal_y = y_final + goal_x_rel * np.sin(theta_final) + goal_y_rel * np.cos(theta_final)

print(f"Episode finished in {steps_taken} steps.")
print(f"Total Reward: {total_reward:.2f}")
print(f"Goal Reached: {success}")
print(f"Minimum distance to goal: {min_distance:.3f}")

# Create animation
fig, ax = plt.subplots(figsize=(10, 10))

# Set up the plot limits
margin = 2
x_min, x_max = min(x_trajectory) - margin, max(x_trajectory) + margin
y_min, y_max = min(y_trajectory) - margin, max(y_trajectory) + margin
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

# Add success radius circle
goal_radius = Circle((goal_x, goal_y), 0.1, color='red', alpha=0.2)
ax.add_patch(goal_radius)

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
    
    # Update arrow for orientation
    if arrow:
        arrow.remove()
    
    arrow_length = 0.3
    dx = arrow_length * np.cos(theta_trajectory[frame])
    dy = arrow_length * np.sin(theta_trajectory[frame])
    arrow = ax.arrow(x_trajectory[frame], y_trajectory[frame], dx, dy, 
                     head_width=0.15, head_length=0.1, fc='orange', ec='orange', zorder=6)
    
    # Update info text
    current_distance = distances_to_goal[frame] if frame < len(distances_to_goal) else 0
    current_reward = rewards_list[frame] if frame < len(rewards_list) else 0
    current_v = actions_list[frame][0] if frame < len(actions_list) else 0
    current_omega = actions_list[frame][1] if frame < len(actions_list) else 0
    info_text.set_text(f"Step: {frame}\nDistance: {current_distance:.3f}m\nReward: {current_reward:.3f}\nLinear Velocity v: {current_v:.3f}\nAngular Velocity ω: {current_omega:.3f}")
    
    # Update title
    title.set_text(f"Unicycle Navigation - Step {frame}/{len(x_trajectory)-1}")
    
    return line, position_scatter, arrow, info_text, title

# Create animation
num_frames = len(x_trajectory)
ani = animation.FuncAnimation(fig, update, frames=num_frames, interval=50, 
                             blit=False, repeat=True)

plt.tight_layout()
plt.show()
