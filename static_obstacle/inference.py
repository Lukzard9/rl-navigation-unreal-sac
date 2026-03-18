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

OBS_DIM = 5  # [theta, goal_x, goal_y, obs_x, obs_y]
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
    actor.load_state_dict(torch.load("static_obstacle.pth"))
    print("Successfully loaded trained weights!")
except FileNotFoundError:
    print("Error: Could not find 'static_obstacle.pth'. Did training finish?")
    exit()

base_env = UnicycleSimulator()
env = GymWrapper(base_env)

print("Starting inference episode...")

x_trajectory = [0.0]
y_trajectory = [0.0]
theta_trajectory = [0.0]
obstacle_x_traj = []
obstacle_y_traj = []
rewards_list = []
distances_to_goal = []

obs, _ = base_env.reset()
total_reward = 0.0
success = False
crashed = False
steps_taken = 0

with set_exploration_type(ExplorationType.MODE), torch.no_grad():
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
        
        obs_x_rel, obs_y_rel = base_env.obstacle
        obs_x_world = x + obs_x_rel * np.cos(theta) - obs_y_rel * np.sin(theta)
        obs_y_world = y + obs_x_rel * np.sin(theta) + obs_y_rel * np.cos(theta)
        obstacle_x_traj.append(obs_x_world)
        obstacle_y_traj.append(obs_y_world)
        
        rewards_list.append(reward)
        distances_to_goal.append(info["distance_to_goal"])
        
        total_reward += reward
        steps_taken += 1
        
        if terminated:
            goal_x = obs[1]
            goal_y = obs[2]
            obs_x = obs[3]
            obs_y = obs[4]
            
            distance_to_goal = np.hypot(goal_x, goal_y)
            distance_to_obstacle = np.hypot(obs_x, obs_y)
            
            if distance_to_obstacle < 0.5:
                crashed = True
            elif distance_to_goal < 0.1:
                success = True
            break
        if truncated:
            break
x_final, y_final, theta_final = base_env.state
goal_x_rel, goal_y_rel = base_env.goal

goal_x = x_final + goal_x_rel * np.cos(theta_final) - goal_y_rel * np.sin(theta_final)
goal_y = y_final + goal_x_rel * np.sin(theta_final) + goal_y_rel * np.cos(theta_final)

print(f"Episode finished in {steps_taken} steps.")
print(f"Total Reward: {total_reward:.2f}")
print(f"Goal Reached: {success} | Crashed: {crashed}")

plt.figure(figsize=(10, 10))

plt.plot(x_trajectory, y_trajectory, label="Unicycle Path", color="blue", linewidth=2)

plt.scatter(x_trajectory[0], y_trajectory[0], color="green", s=100, label="Start (0,0)", zorder=5)

plt.scatter(x_trajectory[-1], y_trajectory[-1], color="orange", s=100, label=f"Final ({x_trajectory[-1]:.2f}, {y_trajectory[-1]:.2f})", zorder=5)

plt.scatter(goal_x, goal_y, color="red", s=200, marker="*", label=f"Goal ({goal_x:.2f}, {goal_y:.2f})", zorder=5)

goal_radius = plt.Circle((goal_x, goal_y), 0.1, color='red', alpha=0.2, label="Success Radius (0.1m)")
plt.gca().add_patch(goal_radius)

# Plot obstacle trajectory
if obstacle_x_traj:
    plt.plot(obstacle_x_traj, obstacle_y_traj, color="gray", linestyle="--", alpha=0.5, linewidth=1.5, label="Obstacle Path")
    obstacle_final_x = obstacle_x_traj[-1]
    obstacle_final_y = obstacle_y_traj[-1]
    obstacle_circle = plt.Circle((obstacle_final_x, obstacle_final_y), 0.5, color='red', alpha=0.3, label="Obstacle (r=0.5m)")
    plt.gca().add_patch(obstacle_circle)

plt.title(f"Unicycle Navigation with Obstacle\nSuccess: {success} | Crashed: {crashed} | Reward: {total_reward:.1f} | Steps: {steps_taken}")
plt.xlabel("X Coordinate (meters)")
plt.ylabel("Y Coordinate (meters)")
plt.axhline(0, color='black', linewidth=0.5, alpha=0.5)
plt.axvline(0, color='black', linewidth=0.5, alpha=0.5)
plt.grid(True, linestyle="--", alpha=0.7)
plt.legend(loc='best')
plt.axis("equal") 

plt.tight_layout()
plt.show()