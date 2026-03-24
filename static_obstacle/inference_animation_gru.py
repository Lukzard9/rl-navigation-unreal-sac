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
    actor.load_state_dict(torch.load("static_obstacle_gru.pth", weights_only=True))
    print("Successfully loaded trained weights!")
except FileNotFoundError:
    print("Error: Could not find 'static_obstacle_gru.pth'. Did training finish?")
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
# Unpack the 6 observations
goal_rel_x0, goal_rel_y0, obs_rel_x0, obs_rel_y0, curr_v, curr_w = obs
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

# ... (Keep the rest of the visualization and plotting code exactly the same) ...