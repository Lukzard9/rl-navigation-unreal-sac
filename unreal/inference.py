import os
import glob
import argparse
import cv2
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym

from tensordict.nn import TensorDictModule, TensorDictSequential
from torchrl.envs import GymWrapper, TransformedEnv, InitTracker
from torchrl.envs.utils import ExplorationType, step_mdp
from torchrl.modules import NormalParamExtractor, TanhNormal, ProbabilisticActor, GRUModule

from ackermann_unreal_env import AckermannUnrealEnv
from config import ACTION_DIM, HIDDEN_DIM, OBS_DIM, GRU_LAYERS

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attn_input = torch.cat([avg_out, max_out], dim=1)
        attn_map = self.conv(attn_input)
        return x * self.sigmoid(attn_map)

class MultiModalActorExtractor(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, hidden_dim=HIDDEN_DIM):
        super().__init__()
        
        self.rgb_early = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1), nn.ReLU(),      
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), nn.ReLU(),     
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1), nn.ReLU()     
        )
        self.rgb_attention = SpatialAttention(kernel_size=7) 
        self.rgb_late = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1), nn.ReLU(),   
            nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=1), nn.ReLU(),   
            nn.AdaptiveAvgPool2d((2, 2))                                          
        )
        
        self.rgb_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 2 * 2, 192), 
            nn.LayerNorm(192),
            nn.ReLU()
        )

        self.depth_early = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=4, stride=2, padding=1), nn.ReLU(),      
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),     
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), nn.ReLU()      
        )
        self.depth_attention = SpatialAttention(kernel_size=7) 
        self.depth_late = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1), nn.ReLU(),     
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1), nn.ReLU(),     
            nn.AdaptiveAvgPool2d((2, 2))                                          
        )
        
        self.depth_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 2 * 2, 64), 
            nn.LayerNorm(64),
            nn.ReLU()
        )
       
        self.goal_expander = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU()
        )

        self.fc = nn.Sequential(
            nn.Linear(192 + 64 + 64, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh()
        )

    def forward(self, rgb, depth, goal_polar):
        batch_shape = rgb.shape[:-3]
        
        rgb_flat = rgb.reshape(-1, *rgb.shape[-3:])
        depth_flat = depth.reshape(-1, *depth.shape[-3:])
        
        rgb_features = self.rgb_early(rgb_flat)
        rgb_features = self.rgb_attention(rgb_features)
        rgb_features = self.rgb_late(rgb_features)
        rgb_out = self.rgb_fc(rgb_features)
        
        depth_features = self.depth_early(depth_flat)
        depth_features = self.depth_attention(depth_features)
        depth_features = self.depth_late(depth_features)
        depth_out = self.depth_fc(depth_features)
        
        rgb_out = rgb_out.reshape(*batch_shape, -1)
        depth_out = depth_out.reshape(*batch_shape, -1)
        expanded_goal = self.goal_expander(goal_polar)
        
        combined = torch.cat([rgb_out, depth_out, expanded_goal], dim=-1)
        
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

class InfoSaverWrapper(gym.Wrapper):
    """Saves the raw info dict so TorchRL doesn't discard it during processing"""
    def __init__(self, env):
        super().__init__(env)
        self.last_info = None
        
    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        self.last_info = info
        return obs, reward, term, trunc, info
        
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_info = info
        return obs, info

class PermuteImageWrapper(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        obs_space = env.observation_space
        self.observation_space = gym.spaces.Dict({
            "rgb": gym.spaces.Box(
                low=np.transpose(obs_space["rgb"].low, (0, 3, 1, 2)),
                high=np.transpose(obs_space["rgb"].high, (0, 3, 1, 2)),
                shape=(env.num_agents, 3, 224, 224),
                dtype=obs_space["rgb"].dtype
            ),
            "depth": gym.spaces.Box(
                low=np.transpose(obs_space["depth"].low, (0, 3, 1, 2)),
                high=np.transpose(obs_space["depth"].high, (0, 3, 1, 2)),
                shape=(env.num_agents, 1, 224, 224),
                dtype=obs_space["depth"].dtype
            ),
            "goal": obs_space["goal"],
            "goal_polar": obs_space["goal_polar"],
            "critic_state": obs_space["critic_state"],
            "obstacles": obs_space["obstacles"]
        })

    def observation(self, obs):
        obs["rgb"] = np.transpose(obs["rgb"], (0, 3, 1, 2))
        obs["depth"] = np.transpose(obs["depth"], (0, 3, 1, 2))
        return obs
    
    def partial_reset(self, indices):
        obs = self.env.partial_reset(indices)
        return self.observation(obs)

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
            in_keys=["rgb", "depth", "goal_polar"],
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
        default_interaction_type=ExplorationType.DETERMINISTIC
    ).to(device)

    return actor, actor_gru

def main():
    parser = argparse.ArgumentParser(description="Run inference and print metrics.")
    parser.add_argument("--model", type=str, default=None, help="Path to the .pth file.")
    args = parser.parse_args()

    NUM_TRIALS = 16
    RECORD_TRIALS = 4

    actor, actor_gru = create_actor()
    
    if args.model:
        checkpoint_path = args.model
    else:
        checkpoints = glob.glob("unreal_*.pth")
        if not checkpoints:
            print("No trained weights (unreal_*.pth) found.")
            exit(1)
        checkpoint_path = max(checkpoints, key=os.path.getctime)
        
    try:
        actor.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
        print(f"Loaded weights from {checkpoint_path}")
    except Exception as e:
        print(f"Error loading {checkpoint_path}: {e}")
        exit(1)

    print(f"Initializing Environment for {NUM_TRIALS} RL inference trials...")
    raw_env = AckermannUnrealEnv(num_agents=1)
    info_saver = InfoSaverWrapper(raw_env)
    base_env = PermuteImageWrapper(info_saver)
    
    env = TransformedEnv(
        GymWrapper(base_env, batch_size=torch.Size([1]), device=device), 
        InitTracker()
    )
    env.append_transform(actor_gru.make_tensordict_primer())

    os.makedirs("rl_inference_videos", exist_ok=True)
    
    results = []
    steps_list = []
    efficiencies = []
    
    all_trajectories = []
    all_obstacles = []

    for trial in range(NUM_TRIALS):
        td = env.reset()
        actor.eval()
        
        info = info_saver.last_info
        start_goal_abs = raw_env.abs_goals[0].copy()
        ideal_dist = np.hypot(start_goal_abs[0], start_goal_abs[1])
        
        theta_G = np.arctan2(start_goal_abs[1], start_goal_abs[0])
        cos_tg, sin_tg = np.cos(-theta_G), np.sin(-theta_G)
        
        xs, ys = [0.0], [0.0]
        trial_obstacles = []
        frames = []
        
        done = False
        steps = 0
        actual_dist = 0.0

        with torch.no_grad():
            while not done and steps < 150:
                # Video Recording
                if trial < RECORD_TRIALS:
                    rgb_t = td.get("rgb")[0].cpu().numpy()     
                    depth_t = td.get("depth")[0].cpu().numpy() 
                    
                    rgb_img = np.transpose(rgb_t, (1, 2, 0))
                    depth_img = np.transpose(depth_t, (1, 2, 0))
                    
                    rgb_img = (rgb_img * 255).astype(np.uint8)
                    depth_img = (depth_img * 255).astype(np.uint8)
                    
                    rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
                    depth_img_3c = np.repeat(depth_img, 3, axis=-1)
                    
                    cv2.line(depth_img_3c, (0, 112), (223, 112), (0, 0, 255), 1)
                    
                    combined = np.concatenate((rgb_img, depth_img_3c), axis=1)
                    frames.append(combined)

                td = actor(td)
                
                if steps % 2 == 0:
                    depth_map = td.get("depth")[0, 0].cpu().numpy() 
                    scan = depth_map[112, :]
                    angles = np.linspace(np.pi/4, -np.pi/4, len(scan))
                    
                    car_pos = info["car_position_m"][0]
                    car_yaw = info["car_orientation_rad"][0]
                    
                    for i in range(0, len(scan), 4):
                        d = scan[i] * 20.0
                        if d < 10.0:
                            ox_rel = d * np.cos(angles[i])
                            oy_rel = d * np.sin(angles[i])
                            
                            ox = car_pos[0] + ox_rel * np.cos(car_yaw) - oy_rel * np.sin(car_yaw)
                            oy = car_pos[1] + ox_rel * np.sin(car_yaw) + oy_rel * np.cos(car_yaw)
                            
                            ox_aligned = ox * cos_tg - oy * sin_tg
                            oy_aligned = ox * sin_tg + oy * cos_tg
                            trial_obstacles.append((ox_aligned, oy_aligned))
                            
                td = env.step(td)
                info = info_saver.last_info 
                
                next_td = td.get("next")
                terminals = next_td.get("terminated").squeeze(-1).item()
                truncations = next_td.get("truncated").squeeze(-1).item()
                
                car_pos = info["car_position_m"][0]
                actual_dist += np.hypot(car_pos[0] - xs[-1], car_pos[1] - ys[-1])
                xs.append(car_pos[0])
                ys.append(car_pos[1])
                
                done = terminals or truncations
                steps += 1
                td = step_mdp(td, keep_other=True)
                
        dist_to_goal = info["distance_to_goal"][0]
        ue_hit = info["ue_hit"][0]
        
        if dist_to_goal < 2.01:
            status = "Success"
        elif ue_hit or terminals:
            status = "Collision"
        else:
            status = "Timeout"
            
        results.append(status)
        steps_list.append(steps)
        
        efficiency = actual_dist / ideal_dist if status == "Success" else 0.0
        if status == "Success":
            efficiencies.append(efficiency)
            
        print(f"Trial {trial+1:2d} | Status: {status:9s} | Steps: {steps:3d} | Efficiency: {efficiency:.2f}")

        if trial < RECORD_TRIALS:
            vid_path = f"rl_inference_videos/rl_trial_{trial}.mp4"
            out = cv2.VideoWriter(vid_path, cv2.VideoWriter_fourcc(*'mp4v'), 10, (448, 224))
            for f in frames: out.write(f)
            out.release()

        aligned_xs, aligned_ys = [], []
        for x, y in zip(xs, ys):
            aligned_xs.append(x * cos_tg - y * sin_tg)
            aligned_ys.append(x * sin_tg + y * cos_tg)
            
        all_trajectories.append((aligned_xs, aligned_ys, ideal_dist, status))
        all_obstacles.extend(trial_obstacles)

    successes = results.count("Success")
    collisions = results.count("Collision")
    timeouts = results.count("Timeout")
    
    avg_steps = np.mean([s for r, s in zip(results, steps_list) if r == "Success"]) if successes > 0 else 0
    avg_eff = np.mean(efficiencies) if efficiencies else 0.0

    print("\n" + "="*50)
    print(" RL INFERENCE RESULTS (16 Trials)")
    print("="*50)
    print(f" Successes : {successes}/16")
    print(f" Collisions: {collisions}/16")
    print(f" Timeouts  : {timeouts}/16")
    print("-" * 50)
    print(f" Avg Steps to Goal (Success only): {avg_steps:.1f}")
    print(f" Path Efficiency   (Success only): {avg_eff:.3f}x ideal length")
    print("="*50)

    plt.figure(figsize=(12, 8))
    
    if all_obstacles:
        oxs, oys = zip(*all_obstacles)
        plt.scatter(oxs, oys, s=1, c='gray', alpha=0.15, label='Detected Geometry')
 
    for aligned_xs, aligned_ys, goal_dist, status in all_trajectories:
        color = 'mediumseagreen' if status == "Success" else ('crimson' if status == "Collision" else 'orange')
        plt.plot(aligned_xs, aligned_ys, c=color, alpha=0.7, linewidth=2)
        
        if status == "Collision":
            plt.scatter([aligned_xs[-1]], [aligned_ys[-1]], c='red', marker='x', s=100, zorder=7)

    if all_trajectories:
        goal_dist = all_trajectories[0][2]
        plt.scatter([goal_dist], [0], c='gold', marker='*', s=200, edgecolors='black', zorder=5)

    plt.scatter([0], [0], c='dodgerblue', marker='s', s=120, edgecolors='black', zorder=6, label='Start')
    
    from matplotlib.lines import Line2D
    custom_lines = [
        Line2D([0], [0], color='mediumseagreen', lw=3),
        Line2D([0], [0], color='crimson', lw=3),
        Line2D([0], [0], color='orange', lw=3),
        Line2D([0], [0], marker='x', color='w', markeredgecolor='red', markersize=10, markeredgewidth=2),
        Line2D([0], [0], marker='*', color='w', markerfacecolor='gold', markeredgecolor='black', markersize=15),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='dodgerblue', markeredgecolor='black', markersize=10)
    ]
    plt.legend(custom_lines, ['Successful Path', 'Collision Path', 'Timeout', 'Crash Location', 'Goal Position', 'Robot Start'])
    
    plt.title("RL Inference Trajectories (Normalized to +X Axis)", fontsize=14)
    plt.xlabel("X (meters) - Forward Progress", fontsize=12)
    plt.ylabel("Y (meters) - Lateral Drift", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.axis('equal') 
    plt.tight_layout()
    
    plt.savefig("rl_inference_trajectories.png", dpi=300)
    print("Saved trajectory plot to 'rl_inference_trajectories.png'")

if __name__ == "__main__":
    main()