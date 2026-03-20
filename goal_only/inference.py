import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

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

plt.figure(figsize=(10, 10))

plt.plot(x_trajectory, y_trajectory, label="Unicycle Path", color="blue", linewidth=2)

plt.scatter(x_trajectory[0], y_trajectory[0], color="green", s=100, label="Start (0,0)", zorder=5)

plt.scatter(x_trajectory[-1], y_trajectory[-1], color="orange", s=100, label=f"Final ({x_trajectory[-1]:.2f}, {y_trajectory[-1]:.2f})", zorder=5)

plt.scatter(goal_x, goal_y, color="red", s=200, marker="*", label=f"Goal ({goal_x:.2f}, {goal_y:.2f})", zorder=5)

goal_radius = plt.Circle((goal_x, goal_y), 0.1, color='red', alpha=0.2, label="Success Radius (0.1m)")
plt.gca().add_patch(goal_radius)

plt.title(f"Unicycle Navigation\nSuccess: {success} | Reward: {total_reward:.1f} | Steps: {steps_taken}")
plt.xlabel("X Coordinate (meters)")
plt.ylabel("Y Coordinate (meters)")
plt.axhline(0, color='black', linewidth=0.5, alpha=0.5)
plt.axvline(0, color='black', linewidth=0.5, alpha=0.5)
plt.grid(True, linestyle="--", alpha=0.7)
plt.legend(loc='best')
plt.axis("equal") 

plt.tight_layout()
plt.show()