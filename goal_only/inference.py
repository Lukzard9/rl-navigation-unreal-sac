import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from torchrl.envs import GymWrapper
from torchrl.envs.utils import set_exploration_type, ExplorationType
from torchrl.modules import NormalParamExtractor, TanhNormal, ProbabilisticActor
from tensordict.nn import TensorDictModule
from tensordict import TensorDict

# Import our custom environment
from uni_simulator import UnicycleSimulator

# ==========================================
# 1. Rebuild the Actor Network Architecture
# ==========================================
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

OBS_DIM = 3
ACTION_DIM = 2

# ==========================================
# 2. Initialize and Load the Trained Model
# ==========================================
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

# Load the weights we saved at the end of training.py
try:
    actor.load_state_dict(torch.load("unicycle_sac_actor.pth"))
    print("Successfully loaded trained weights!")
except FileNotFoundError:
    print("Error: Could not find 'unicycle_sac_actor.pth'. Did training finish?")
    exit()

# ==========================================
# 3. Run an Evaluation Episode
# ==========================================
# Create the environment
base_env = UnicycleSimulator()
env = GymWrapper(base_env)

print("Starting inference episode...")

# Track trajectory manually to get absolute (x, y) coordinates
x_trajectory = [0.0]  # Start at origin
y_trajectory = [0.0]
theta_trajectory = [0.0]
rewards_list = []
distances_to_goal = []

# Reset environment and get initial observation
obs, _ = base_env.reset()
total_reward = 0.0
success = False
steps_taken = 0

with set_exploration_type(ExplorationType.MODE), torch.no_grad():
    for step in range(1000):
        # Convert observation to tensor and get action from policy
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        
        # Get action from policy using TensorDict
        actor_input = TensorDict({"observation": obs_tensor}, batch_size=[1])
        actor_output = actor(actor_input)
        action = actor_output["action"].squeeze(0).numpy()
        
        # Step environment
        obs, reward, terminated, truncated, info = base_env.step(action)
        
        # Track trajectory from environment state
        x, y, theta = base_env.state
        x_trajectory.append(x)
        y_trajectory.append(y)
        theta_trajectory.append(theta)
        rewards_list.append(reward)
        distances_to_goal.append(info["distance_to_goal"])
        
        total_reward += reward
        steps_taken += 1
        
        if terminated:
            success = True
            break
        if truncated:
            break

# Get goal coordinates (initial goal in world frame)
# We need to backtrack to find the initial goal
# The goal in base_env is in the unicycle's current frame, so we compute the absolute goal
# absolute_goal = current_position + rotation(relative_goal, -theta)
x_final, y_final, theta_final = base_env.state
goal_x_rel, goal_y_rel = base_env.goal

# Rotate back to world frame
goal_x = x_final + goal_x_rel * np.cos(theta_final) - goal_y_rel * np.sin(theta_final)
goal_y = y_final + goal_x_rel * np.sin(theta_final) + goal_y_rel * np.cos(theta_final)

print(f"Episode finished in {steps_taken} steps.")
print(f"Total Reward: {total_reward:.2f}")
print(f"Goal Reached: {success}")

# ==========================================
# 4. Plot the Trajectory
# ==========================================
plt.figure(figsize=(10, 10))

# Plot the path the unicycle took
plt.plot(x_trajectory, y_trajectory, label="Unicycle Path", color="blue", linewidth=2)

# Mark the start position
plt.scatter(x_trajectory[0], y_trajectory[0], color="green", s=100, label="Start (0,0)", zorder=5)

# Mark the final position
plt.scatter(x_trajectory[-1], y_trajectory[-1], color="orange", s=100, label=f"Final ({x_trajectory[-1]:.2f}, {y_trajectory[-1]:.2f})", zorder=5)

# Mark the goal position
plt.scatter(goal_x, goal_y, color="red", s=200, marker="*", label=f"Goal ({goal_x:.2f}, {goal_y:.2f})", zorder=5)

# Draw a circle representing the 0.1m success radius around the goal
goal_radius = plt.Circle((goal_x, goal_y), 0.1, color='red', alpha=0.2, label="Success Radius (0.1m)")
plt.gca().add_patch(goal_radius)

# Formatting
plt.title(f"Unicycle Navigation\nSuccess: {success} | Reward: {total_reward:.1f} | Steps: {steps_taken}")
plt.xlabel("X Coordinate (meters)")
plt.ylabel("Y Coordinate (meters)")
plt.axhline(0, color='black', linewidth=0.5, alpha=0.5)
plt.axvline(0, color='black', linewidth=0.5, alpha=0.5)
plt.grid(True, linestyle="--", alpha=0.7)
plt.legend(loc='best')
plt.axis("equal") # Ensure X and Y scales are visually 1:1

plt.tight_layout()
plt.show()