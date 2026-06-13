from collections import deque

import torch
import torch.nn as nn
import numpy as np
import re
from pathlib import Path
from tqdm import tqdm
import gymnasium as gym

from tensordict.nn import TensorDictModule, TensorDictSequential
from tensordict import TensorDictBase

from torchrl.envs import GymWrapper, TransformedEnv, InitTracker
from torchrl.envs.utils import set_exploration_type, ExplorationType
from torchrl.envs.transforms import BurnInTransform, RewardSum
from torchrl.modules import NormalParamExtractor, TanhNormal, ProbabilisticActor, GRUModule, set_recurrent_mode
from torchrl.objectives import SACLoss, SoftUpdate
from torchrl.collectors import Collector
from torchrl.data import ReplayBuffer, LazyMemmapStorage, LazyTensorStorage
from torchrl.data.replay_buffers.samplers import SliceSampler
from torchrl.record.loggers.tensorboard import TensorboardLogger
from torchrl.envs.utils import step_mdp

from ackermann_unreal_env import AckermannUnrealEnv
from config import ACTION_DIM, BATCH_SIZE, BUFFER_SIZE, BURN_IN_LEN, EVAL_INTERVAL, EPS, FRAMES_PER_BATCH, GAMMA, GRU_LAYERS, HIDDEN_DIM, INIT_RANDOM_FRAMES, LR_ACTOR, LR_ALPHA, LR_CRITIC, OBS_DIM, SEQ_LEN, TARGET_ENTROPY, TOTAL_FRAMES, UPDATES_PER_BATCH, NUM_AGENTS, MAX_STEPS, EVAL_SUCCESS_RADIUS, SYNC_SCALE_FACTOR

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
        # x is a spatial feature map [Batch, Channels, Height, Width]
        
        avg_out = torch.mean(x, dim=1, keepdim=True)   # [Batch, 1, H, W]
        max_out, _ = torch.max(x, dim=1, keepdim=True) # [Batch, 1, H, W]
        
        attn_input = torch.cat([avg_out, max_out], dim=1) # [Batch, 2, H, W]
        
        attn_map = self.conv(attn_input)
        
        return x * self.sigmoid(attn_map)

class MultiModalActorExtractor(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, hidden_dim=HIDDEN_DIM):
        super().__init__()
        
        self.rgb_early = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1), nn.ReLU(),      # 112x112
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), nn.ReLU(),     # 56x56
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1), nn.ReLU()     # 28x28
        )
        self.rgb_attention = SpatialAttention(kernel_size=7) # Apply at 28x28
        self.rgb_late = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1), nn.ReLU(),   # 14x14 
            nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=1), nn.ReLU(),   # 7x7
            nn.AdaptiveAvgPool2d((2, 2))                                          # 2x2
        )
        
        self.rgb_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 2 * 2, 192), # 192 features
            nn.LayerNorm(192),
            nn.ReLU()
        )

        self.depth_early = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=4, stride=2, padding=1), nn.ReLU(),      # 112x112
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(),     # 56x56
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), nn.ReLU()      # 28x28
        )
        self.depth_attention = SpatialAttention(kernel_size=7) # Apply at 28x28
        self.depth_late = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1), nn.ReLU(),     # 14x14
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1), nn.ReLU(),     # 7x7
            nn.AdaptiveAvgPool2d((2, 2))                                          # 2x2
        )
        
        self.depth_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 2 * 2, 64), # 64 features
            nn.LayerNorm(64),
            nn.ReLU()
        )
       
        self.goal_expander = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU()
        )

        # 192 (RGB) + 64 (Depth) + 64 (Goal) = 320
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

class CriticFeatureExtractor(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, hidden_dim=HIDDEN_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + 4 + 40, 256), # +4 critic_state, + 20 obstacles coordinates
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh()
        )
    def forward(self, goal_polar, critic_state, obstacles):
        obs = torch.cat([goal_polar, critic_state, obstacles], dim=-1)
        return self.net(obs)

class CriticHead(nn.Module):
    def __init__(self, hidden_dim=HIDDEN_DIM, action_dim=ACTION_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim + action_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )
    def forward(self, features, action):
        return self.net(torch.cat([features, action], dim=-1))

actor_gru = GRUModule(
        input_size=HIDDEN_DIM, hidden_size=HIDDEN_DIM, 
        num_layers=GRU_LAYERS,
        in_keys=["actor_features", "recurrent_state_a"], 
        out_keys=["actor_features", ("next", "recurrent_state_a")]
).to(device)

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
    default_interaction_type=ExplorationType.RANDOM
).to(device)

critic_gru = GRUModule(
        input_size=HIDDEN_DIM, hidden_size=HIDDEN_DIM, 
        num_layers=GRU_LAYERS,
        in_keys=["critic_features", "recurrent_state_c"], 
        out_keys=["critic_features", ("next", "recurrent_state_c")]
).to(device)

critic_module = TensorDictSequential(
    TensorDictModule(
        CriticFeatureExtractor(OBS_DIM, HIDDEN_DIM), 
        in_keys=["goal_polar", "critic_state", "obstacles"], out_keys=["critic_features"]
    ),
    critic_gru,
    TensorDictModule(
        CriticHead(HIDDEN_DIM, ACTION_DIM), 
        in_keys=["critic_features", "action"], out_keys=["state_action_value"]
    )
).to(device)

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
    
class UnrealGymWrapper(GymWrapper):
    def _reset(self, tensordict: TensorDictBase = None, **kwargs) -> TensorDictBase:
        is_partial = tensordict is not None and "_reset" in tensordict.keys() and not tensordict.get("_reset").all()
        
        if not is_partial:
            return super()._reset(tensordict, **kwargs)
            
        reset_mask = tensordict.get("_reset")
        indices = reset_mask.squeeze(-1).nonzero().flatten().tolist()
        
        new_obs = self._env.partial_reset(indices)
        
        out_dict = tensordict.empty()
        
        for key, val in new_obs.items():
            out_dict.set(key, torch.as_tensor(val, device=self.device))
            
        dones = torch.zeros_like(tensordict.get("done", torch.zeros_like(reset_mask)))
        out_dict.set("done", dones)
        out_dict.set("terminated", dones.clone())
        out_dict.set("truncated", dones.clone())
        
        return out_dict

base_env = PermuteImageWrapper(AckermannUnrealEnv(num_agents=NUM_AGENTS))

env = TransformedEnv(
    UnrealGymWrapper(base_env, batch_size=torch.Size([NUM_AGENTS])), 
    InitTracker()
)
env.append_transform(actor_gru.make_tensordict_primer())
env.append_transform(critic_gru.make_tensordict_primer())
env.append_transform(RewardSum())

actor_burn_in_module = TensorDictSequential(
    actor_module[0],
    actor_gru
)

critic_burn_in_module = TensorDictSequential(
    critic_module[0],
    critic_gru
)

burn_in_transform = BurnInTransform(
    modules=[actor_burn_in_module, critic_burn_in_module],
    burn_in=BURN_IN_LEN
)

replay_buffer = ReplayBuffer(
    storage=LazyTensorStorage(max_size=BUFFER_SIZE, device=device),
    sampler=SliceSampler(
        slice_len=SEQ_LEN,
        end_key=("next", "terminated"),
        truncated_key=("next", "truncated"),
        strict_length=True 
    ),
    batch_size=BATCH_SIZE
)

collector = Collector(
    env,
    actor,
    frames_per_batch=FRAMES_PER_BATCH,
    total_frames=TOTAL_FRAMES,
    init_random_frames=INIT_RANDOM_FRAMES,
    device=device,
    storing_device="cpu"
)

loss = SACLoss(
    actor_network=actor,
    qvalue_network=critic_module,
    num_qvalue_nets=2,
    loss_function="smooth_l1",
    target_entropy=TARGET_ENTROPY,
    deactivate_vmap=True
).to(device) 

loss.make_value_estimator(gamma=GAMMA)
target_updater = SoftUpdate(loss, eps=EPS)

optimizer_actor = torch.optim.Adam(loss.actor_network_params.flatten_keys().values(), lr=LR_ACTOR, weight_decay=1e-4)
optimizer_critic = torch.optim.Adam(loss.qvalue_network_params.flatten_keys().values(), lr=LR_CRITIC, weight_decay=1e-4)
optimizer_alpha = torch.optim.Adam([loss.log_alpha], lr=LR_ALPHA)

pbar = tqdm(total=TOTAL_FRAMES)
next_eval_frame = EVAL_INTERVAL
total_frames = 0

def get_next_exp_name(log_root="tb_logs", prefix="unreal_v"):
    root = Path(log_root)
    if not root.exists():
        return f"{prefix}1"
    pattern = re.compile(rf"^{re.escape(prefix)}(\d+)$")
    max_idx = 0
    for child in root.iterdir():
        if not child.is_dir():
            continue
        match = pattern.match(child.name)
        if match:
            max_idx = max(max_idx, int(match.group(1)))
    return f"{prefix}{max_idx + 1}"

exp_name = get_next_exp_name()
logger = TensorboardLogger(exp_name=exp_name)
print(f"TensorBoard run name: {exp_name}")

rolling_rewards = deque(maxlen=20) 
total_episodes = 0

for i, batch in enumerate(collector):

    current_frames = batch.numel()
    total_frames += current_frames

    truncated = batch.get(("next", "truncated")).clone()
    truncated[:, -1] = True
    batch.set(("next", "truncated"), truncated)

    done = batch.get(("next", "done")).clone()
    done[:, -1] = True
    batch.set(("next", "done"), done)

    batch = batch.reshape(-1)
    replay_buffer.extend(batch)

    if len(replay_buffer) >= BATCH_SIZE:
        for update_idx in range(UPDATES_PER_BATCH):
            
            sampled_batch = replay_buffer.sample()
            sampled_batch = sampled_batch.reshape(-1, SEQ_LEN)
            sampled_batch = sampled_batch.to(device, non_blocking=True)
            
            sampled_batch = burn_in_transform(sampled_batch)

            optimizer_actor.zero_grad(set_to_none=True)
            optimizer_critic.zero_grad(set_to_none=True)
            optimizer_alpha.zero_grad(set_to_none=True)

            with set_recurrent_mode(True):
                loss_dict = loss(sampled_batch)
            
            total_loss = loss_dict["loss_qvalue"] + loss_dict["loss_actor"] + loss_dict["loss_alpha"]

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(loss.parameters(), max_norm=1.0)

            optimizer_actor.step()
            optimizer_critic.step()
            optimizer_alpha.step()

            target_updater.step()

            if update_idx == UPDATES_PER_BATCH - 1:

                logger.log_scalar("loss/actor", loss_dict["loss_actor"].item(), step=total_frames)
                logger.log_scalar("loss/critic", loss_dict["loss_qvalue"].item(), step=total_frames)
                logger.log_scalar("loss/alpha", loss_dict["loss_alpha"].item(), step=total_frames)
                
                with torch.no_grad():
                    test_out = actor_module(sampled_batch[0:1].clone())
                    loc = test_out.get("loc")
                    scale = test_out.get("scale")
                    action = test_out.get("action")
                    
                    logger.log_scalar("debug/actor_loc_mean", loc.mean().item(), step=total_frames)
                    logger.log_scalar("debug/actor_loc_max_abs", loc.abs().max().item(), step=total_frames)
                    logger.log_scalar("debug/actor_scale_mean", scale.mean().item(), step=total_frames)
                    logger.log_scalar("debug/actor_scale_min", scale.min().item(), step=total_frames)
                    logger.log_scalar("debug/action_abs_mean", action.abs().mean().item(), step=total_frames)
                
                rec_a = sampled_batch.get("recurrent_state_a", None)
                rec_c = sampled_batch.get("recurrent_state_c", None)
                
                if rec_a is not None:
                    logger.log_scalar("debug/gru_actor_hidden_max", rec_a.abs().max().item(), step=total_frames)
                    logger.log_scalar("debug/gru_actor_hidden_mean", rec_a.abs().mean().item(), step=total_frames)
    if i % 4 == 0:
        dones = batch.get(("next", "done")).squeeze(-1)
        if dones.any():
            finished_episode_rewards = batch["next", "episode_reward"].squeeze(-1)[dones]
            
            rolling_rewards.extend(finished_episode_rewards.tolist())
            total_episodes += len(finished_episode_rewards)
            
            smoothed_proxy_score = np.mean(rolling_rewards)
            
            print(f"Batch: {i} | Total Episodes: {total_episodes} | "
                f"Smoothed Proxy (Last {len(rolling_rewards)}): {smoothed_proxy_score:.2f}")
    
    if total_frames >= next_eval_frame:
        print(f"\n[{total_frames} Frames] Running Evaluation Loop...")
        
        actor.eval()
        
        td = env.reset()
        
        ep_rewards = torch.zeros(NUM_AGENTS, device=device)
        crashed = torch.zeros(NUM_AGENTS, dtype=torch.bool, device=device)
        success = torch.zeros(NUM_AGENTS, dtype=torch.bool, device=device)
        timed_out = torch.zeros(NUM_AGENTS, dtype=torch.bool, device=device)
        
        done_mask = torch.zeros(NUM_AGENTS, dtype=torch.bool, device=device)
        steps = 0
        
        with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC), set_recurrent_mode(True):
            while not done_mask.all() and steps < MAX_STEPS:
                td = actor(td)
                td = env.step(td)
                
                next_td = td.get("next")
                step_rewards = next_td.get("reward").squeeze(-1)
                terminals = next_td.get("terminated").squeeze(-1)
                truncations = next_td.get("truncated").squeeze(-1)
                
                goals = next_td.get("goal")
                
                dists = torch.linalg.norm(goals, dim=-1) * SYNC_SCALE_FACTOR
                
                active_mask = ~done_mask
                
                ep_rewards[active_mask] += step_rewards[active_mask]
                
                just_succeeded = (dists < EVAL_SUCCESS_RADIUS) & active_mask
                success[just_succeeded] = True
                
                just_crashed = terminals & active_mask & ~just_succeeded
                crashed[just_crashed] = True
                
                just_truncated = truncations & active_mask
                timed_out[just_truncated] = True
                
                td = step_mdp(td, keep_other=True)
                
                done_mask = done_mask | terminals | truncations
                steps += 1
        
        actor.train()
        
        print("-" * 60)
        for agent_idx in range(NUM_AGENTS):
            if success[agent_idx]:
                status = "Success"
            elif crashed[agent_idx]:
                status = "Crash"
            elif timed_out[agent_idx]:
                status = "Time Out"
            else:
                status = "Unknown"
                
            print(f"Agent {agent_idx} | Reward: {ep_rewards[agent_idx].item():>8.2f} | Status: {status}")
        print("-" * 60)

        logger.log_scalar("eval/mean_reward", ep_rewards.mean().item(), step=total_frames)
        logger.log_scalar("eval/success_rate", success.float().mean().item(), step=total_frames)
        logger.log_scalar("eval/crash_rate", crashed.float().mean().item(), step=total_frames)
        logger.log_scalar("eval/timeout_rate", timed_out.float().mean().item(), step=total_frames)
        
        torch.save(actor.state_dict(), f"unreal_{total_frames}.pth")  
        
        try:
            collector.reset()
        except Exception as e:
            print(f"[Warning] Could not automatically reset collector state: {e}")
            
        next_eval_frame += EVAL_INTERVAL           
    
    pbar.update(current_frames)

pbar.close()