import torch
import torch.nn as nn
import numpy as np
import time

from tensordict.nn import TensorDictModule, TensorDictSequential
from tensordict import TensorDict

from torchrl.envs.utils import set_exploration_type, ExplorationType
from torchrl.modules import NormalParamExtractor, TanhNormal, ProbabilisticActor, GRUModule

from ackermann_unreal_env import AckermannUnrealEnv
from config import ACTION_DIM, HIDDEN_DIM, OBS_DIM, GRU_LAYERS

import gymnasium as gym

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True

class MultiModalActorExtractor(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, hidden_dim=HIDDEN_DIM):
        super().__init__()
        
        # RGB Stream (3 channels in)
        self.rgb_cnn = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1), nn.ReLU(),      # Output: 64x64
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), nn.ReLU(),     # Output: 32x32
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1), nn.ReLU(),    # Output: 16x16
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1), nn.ReLU(),   # Output: 8x8
            nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=1), nn.ReLU(),   # Output: 4x4
            nn.Flatten() # 256 * 4 * 4 = 4096
        )
        
        # Depth Stream (1 channel in)
        self.depth_cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1), nn.ReLU(),      # Output: 64x64
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), nn.ReLU(),     # Output: 32x32
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1), nn.ReLU(),    # Output: 16x16
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1), nn.ReLU(),   # Output: 8x8
            nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=1), nn.ReLU(),   # Output: 4x4
            nn.Flatten() # 256 * 4 * 4 = 4096
        )
        
        # Fusion layer for visual features (4096 + 4096 = 8192)
        self.visual_fc = nn.Sequential(
            nn.Linear(8192, 256),
            nn.LayerNorm(256),
            nn.ReLU()
        )

        # Goal expander (Unchanged)
        self.goal_expander = nn.Sequential(
            nn.Linear(obs_dim, 12),
            nn.ReLU(),
            nn.Linear(12, 12),
            nn.ReLU()
        )

        # Final combining layer before the GRU (Unchanged)
        self.fc = nn.Sequential(
            nn.Linear(256 + 12, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh()
        )

    def forward(self, rgb, depth, goal):
        # Extract the batch shape safely for TensorDict compatibility
        batch_shape = rgb.shape[:-3]
        
        # Flatten time and batch dimensions for CNN processing
        rgb_flat = rgb.reshape(-1, *rgb.shape[-3:])
        depth_flat = depth.reshape(-1, *depth.shape[-3:])
        
        # Pass through independent streams
        rgb_features = self.rgb_cnn(rgb_flat)
        depth_features = self.depth_cnn(depth_flat)
        
        # Concatenate and fuse the visual features
        fused_vision = torch.cat([rgb_features, depth_features], dim=-1)
        visual_out = self.visual_fc(fused_vision)
        
        # Restore the batch/time shape
        visual_out = visual_out.reshape(*batch_shape, -1)
        
        # Expand goal and concatenate with fused visual features
        expanded_goal = self.goal_expander(goal)
        combined = torch.cat([visual_out, expanded_goal], dim=-1)
        
        return self.fc(combined)

class ActorHead(nn.Module):
    def __init__(self, hidden_dim=HIDDEN_DIM, action_dim=ACTION_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 2 * action_dim),
            NormalParamExtractor(scale_lb=1e-4) 
        )
    def forward(self, features):
        return self.net(features)

class PermuteImageWrapper(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        obs_space = env.observation_space
        self.observation_space = gym.spaces.Dict({
            "rgb": gym.spaces.Box(
                low=np.transpose(obs_space["rgb"].low, (2, 0, 1)),
                high=np.transpose(obs_space["rgb"].high, (2, 0, 1)),
                shape=(3, 128, 128),
                dtype=obs_space["rgb"].dtype
            ),
            "depth": gym.spaces.Box(
                low=np.transpose(obs_space["depth"].low, (2, 0, 1)),
                high=np.transpose(obs_space["depth"].high, (2, 0, 1)),
                shape=(1, 128, 128),
                dtype=obs_space["depth"].dtype
            ),
            "goal": obs_space["goal"],
            "goal_polar": obs_space["goal_polar"],
            "critic_state": obs_space["critic_state"],
            "obstacles": obs_space["obstacles"]
        })

    def observation(self, obs):
        obs["rgb"] = np.transpose(obs["rgb"], (2, 0, 1))
        obs["depth"] = np.transpose(obs["depth"], (2, 0, 1))
        return obs

def create_actor():
    actor_gru = GRUModule(
            input_size=HIDDEN_DIM, hidden_size=HIDDEN_DIM, 
            num_layers=GRU_LAYERS,
            in_keys=["actor_features", "recurrent_state_a"], 
            out_keys=["actor_features", ("next", "recurrent_state_a")]
    )

    actor_module = TensorDictSequential(
        TensorDictModule(
            MultiModalActorExtractor(obs_dim=OBS_DIM, hidden_dim=HIDDEN_DIM), 
            in_keys=["rgb", "depth", "goal"],
            out_keys=["actor_features"]
        ),
        actor_gru,
        TensorDictModule(
            ActorHead(HIDDEN_DIM, ACTION_DIM), 
            in_keys=["actor_features"], out_keys=["loc", "scale"]
        )
    ).to(device)

    actor = ProbabilisticActor(
        module=actor_module,
        in_keys=["loc", "scale"],
        out_keys=["action"],
        distribution_class=TanhNormal,
        default_interaction_type=ExplorationType.RANDOM
    ).to(device)

    return actor


if __name__ == "__main__":
    import glob
    import os
    import argparse

    parser = argparse.ArgumentParser(description="Run inference with the trained model.")
    parser.add_argument("--model", type=str, default=None,
                        help="Path to the .pth file. If not provided, the latest unreal_*.pth is used.")
    args = parser.parse_args()

    actor = create_actor()
    
    if args.model:
        checkpoint_path = args.model
        if not os.path.exists(checkpoint_path):
            print(f"Error: Could not find '{checkpoint_path}'.")
            exit(1)
    else:
        checkpoints = glob.glob("unreal_*.pth")
        if not checkpoints:
            print("No trained weights (unreal_*.pth) found.")
            exit(1)
        checkpoint_path = max(checkpoints, key=os.path.getctime)
        
    try:
        actor.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
        print(f"Successfully loaded trained weights from {checkpoint_path}!")
    except Exception as e:
        print(f"Error loading {checkpoint_path}: {e}")
        exit(1)

    base_env = PermuteImageWrapper(AckermannUnrealEnv())

    num_episodes = 10
    total_rewards = []
    statuses = []

    print(f"\nStarting {num_episodes} inference episodes...")
    for ep in range(num_episodes):
        obs, _ = base_env.reset()
        
        # Initialize GRU hidden state for a batch of 1
        recurrent_state_a = torch.zeros(1, 1, GRU_LAYERS, HIDDEN_DIM, device=device)

        ep_reward = 0.0
        steps = 0
        min_dist = float('inf')
        finished_status = "timeout"

        with set_exploration_type(ExplorationType.DETERMINISTIC), torch.no_grad():
            for step in range(300): # max_steps is 300 in env
                
                rgb_t = torch.as_tensor(obs["rgb"], dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)
                depth_t = torch.as_tensor(obs["depth"], dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)
                goal_t = torch.as_tensor(obs["goal"], dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)
                is_init = torch.tensor([[[step == 0]]], dtype=torch.bool, device=device)
                
                actor_input = TensorDict(
                    {
                        "rgb": rgb_t,
                        "depth": depth_t,
                        "goal": goal_t,
                        "recurrent_state_a": recurrent_state_a,
                        "is_init": is_init
                    },
                    batch_size=[1, 1],
                    device=device
                )
                
                actor_output = actor(actor_input)
                
                # Get action and new hidden state
                action = actor_output["action"].squeeze().cpu().numpy()
                recurrent_state_a = actor_output["next", "recurrent_state_a"]

                obs, reward, terminated, truncated, info = base_env.step(action)
                
                ep_reward += reward
                steps += 1
                
                dist = info.get("distance_to_goal", float('inf'))
                min_dist = min(min_dist, dist)

                if terminated and info.get("ue_hit", False):
                    finished_status = "crash"
                    break
                elif min_dist < 2.0: # goal_radius is 2
                    # The car successfully reached the goal.
                    # It might continue giving rewards, but we consider it a success.
                    # We can keep going or break early. The prompt didn't specify to break,
                    # but typically success ends it or we wait for truncate.
                    finished_status = "success"
                    # break  # Break if we want to stop upon reaching goal
                
                if truncated:
                    if finished_status != "success": # If we never hit the radius
                        finished_status = "timeout"
                    break

        total_rewards.append(ep_reward)
        statuses.append(finished_status)
        print(f"Episode {ep+1}/{num_episodes} - Reward: {ep_reward:.2f} - Status: {finished_status} (min dist: {min_dist:.2f})")

    # Final summary
    avg_reward = sum(total_rewards) / num_episodes
    crashes = statuses.count("crash")
    successes = statuses.count("success")
    timeouts = statuses.count("timeout")

    print("\n" + "="*40)
    print("INFERENCE SUMMARY")
    print("="*40)
    print(f"Total Runs: {num_episodes}")
    print(f"Average Reward: {avg_reward:.2f}")
    print(f"Successes: {successes}")
    print(f"Crashes: {crashes}")
    print(f"Timeouts: {timeouts}")
    print("="*40)
