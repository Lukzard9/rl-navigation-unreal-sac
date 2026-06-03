from collections import deque

import torch
import torch.nn as nn
import numpy as np
import re
from pathlib import Path
from tqdm import tqdm
import gymnasium as gym
import torchvision.utils as vutils

from tensordict.nn import TensorDictModule, TensorDictSequential
from tensordict import TensorDictBase

from torchrl.envs import GymWrapper, TransformedEnv, InitTracker
from torchrl.envs.utils import set_exploration_type, ExplorationType
from torchrl.envs.transforms import BurnInTransform, RewardSum, Transform
from torchrl.modules import NormalParamExtractor, TanhNormal, ProbabilisticActor, GRUModule, set_recurrent_mode
from torchrl.objectives import SACLoss, SoftUpdate
from torchrl.collectors import Collector
from torchrl.data import ReplayBuffer, LazyMemmapStorage, LazyTensorStorage
from torchrl.data.replay_buffers.samplers import SliceSampler
from torchrl.record.loggers.tensorboard import TensorboardLogger

from ackermann_unreal_env import AckermannUnrealEnv
from config import ACTION_DIM, BATCH_SIZE, BUFFER_SIZE, BURN_IN_LEN, EVAL_INTERVAL, EPS, FRAMES_PER_BATCH, GAMMA, GRU_LAYERS, HIDDEN_DIM, INIT_RANDOM_FRAMES, LR_ACTOR, LR_ALPHA, LR_CRITIC, OBS_DIM, SEQ_LEN, TARGET_ENTROPY, TOTAL_FRAMES, UPDATES_PER_BATCH, NUM_AGENTS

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
        
        # Fusion layer (4096 + 4096 = 8192)
        self.visual_fc = nn.Sequential(
            nn.Linear(8192, 256),
            nn.LayerNorm(256),
            nn.ReLU()
        )
       
        self.goal_expander = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU()
        )

        self.fc = nn.Sequential(
            nn.Linear(256 + 64, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh()
        )

    def forward(self, rgb, depth, goal):
        batch_shape = rgb.shape[:-3]
        
        rgb_flat = rgb.reshape(-1, *rgb.shape[-3:])
        depth_flat = depth.reshape(-1, *depth.shape[-3:])
        
        rgb_features = self.rgb_cnn(rgb_flat)
        depth_features = self.depth_cnn(depth_flat)
        
        fused_vision = torch.cat([rgb_features, depth_features], dim=-1)
        visual_out = self.visual_fc(fused_vision)
        
        visual_out = visual_out.reshape(*batch_shape, -1)
        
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

class CriticFeatureExtractor(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, hidden_dim=HIDDEN_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + 4 + 20 * NUM_AGENTS, 256), # +4 critic_state, +20 * num_agents obstacles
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

critic_gru = GRUModule(
        input_size=HIDDEN_DIM, hidden_size=HIDDEN_DIM, 
        num_layers=GRU_LAYERS,
        in_keys=["critic_features", "recurrent_state_c"], 
        out_keys=["critic_features", ("next", "recurrent_state_c")]
)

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
                shape=(env.num_agents, 3, 128, 128),
                dtype=obs_space["rgb"].dtype
            ),
            "depth": gym.spaces.Box(
                low=np.transpose(obs_space["depth"].low, (0, 3, 1, 2)),
                high=np.transpose(obs_space["depth"].high, (0, 3, 1, 2)),
                shape=(env.num_agents, 1, 128, 128),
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

base_env = PermuteImageWrapper(AckermannUnrealEnv(num_agents=NUM_AGENTS))

env = TransformedEnv(
    GymWrapper(base_env, batch_size=torch.Size([NUM_AGENTS])), 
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

class ReshapeTransform(Transform):
    def __init__(self, batch_size, seq_len):
        super().__init__()
        self.b = batch_size // seq_len
        self.t = seq_len

    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        return tensordict.view(self.b, self.t)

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
replay_buffer.append_transform(ReshapeTransform(BATCH_SIZE, SEQ_LEN))
replay_buffer.append_transform(burn_in_transform)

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

total_batches = TOTAL_FRAMES // FRAMES_PER_BATCH
total_updates = total_batches * UPDATES_PER_BATCH

pbar = tqdm(total=TOTAL_FRAMES)
eval_interval = EVAL_INTERVAL
next_eval_frame = eval_interval
total_frames = 0

def get_next_exp_name(log_root="tb_logs", prefix="ackerman_noise_v"):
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

    replay_buffer.extend(batch)

    if len(replay_buffer) >= BATCH_SIZE:
        for update_idx in range(UPDATES_PER_BATCH):

            sampled_batch = replay_buffer.sample()
            
            sampled_batch = sampled_batch.to(device, non_blocking=True)
            # sampled_batch = burn_in_transform(sampled_batch)
            
            # if update_idx == 0:
            #     img_dir = Path(__file__).parent / "img"
            #     img_dir.mkdir(parents=True, exist_ok=True)
            #     # Ensure tensor is sent back to CPU for standard saving
            #     rgb_img = sampled_batch.get("rgb")[0, 0].float().cpu()
            #     depth_img = sampled_batch.get("depth")[0, 0].float().cpu()
            #     vutils.save_image(rgb_img, img_dir / f"rgb_batch_{i}.png", normalize=True)
            #     vutils.save_image(depth_img, img_dir / f"depth_batch_{i}.png", normalize=True)

            optimizer_actor.zero_grad(set_to_none=True)
            optimizer_critic.zero_grad(set_to_none=True)
            optimizer_alpha.zero_grad(set_to_none=True)

            with set_recurrent_mode(True):
                loss_dict = loss(sampled_batch)

            total_loss = loss_dict["loss_qvalue"] + loss_dict["loss_actor"] + loss_dict["loss_alpha"]
            total_loss.backward()
            
            # actor_grad_norm = torch.nn.utils.clip_grad_norm_(loss.actor_network_params.flatten_keys().values(), max_norm=float('inf'))
            # critic_grad_norm = torch.nn.utils.clip_grad_norm_(loss.qvalue_network_params.flatten_keys().values(), max_norm=float('inf'))

            torch.nn.utils.clip_grad_norm_(loss.parameters(), max_norm=1.0)

            optimizer_actor.step()
            optimizer_critic.step()
            optimizer_alpha.step()

            target_updater.step()

            if update_idx == UPDATES_PER_BATCH - 1:
                # logger.log_scalar("debug/actor_grad_norm", actor_grad_norm.item(), step=total_frames)
                # logger.log_scalar("debug/critic_grad_norm", critic_grad_norm.item(), step=total_frames)

                # with torch.no_grad():
                #     # Pass dummy actions through the critic to see what Q-values it is predicting
                #     test_q_out = critic_module(sampled_batch[0:1].clone())
                #     q_vals = test_q_out.get("state_action_value")
                #     logger.log_scalar("debug/q_value_mean", q_vals.mean().item(), step=total_frames)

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
                f"Latest Ep Reward: {finished_episode_rewards[-1].item():.2f} | "
                f"Smoothed Proxy (Last {len(rolling_rewards)}): {smoothed_proxy_score:.2f}")
    
    # # Evaluation
    # if total_frames > 0 and total_frames >= next_eval_frame:
    #     next_eval_frame += eval_interval
    #     with set_exploration_type(ExplorationType.DETERMINISTIC), torch.no_grad():
    #         eval_rewards = []
    #         eval_lengths = []
    #         successes = 0
    #         timeouts = 0
    #         crashes = 0
    #         for _ in range(10):
    #             # TorchRL handles env(CPU) + actor(GPU) device logic internally
    #             eval_rollout = env.rollout(max_steps=1000, policy=actor)
                
    #             # Copy back to CPU safely
    #             eval_rollout = eval_rollout.to("cpu")
                
    #             eval_reward = eval_rollout["next", "reward"].sum().item()
    #             eval_rewards.append(eval_reward)
    #             eval_lengths.append(eval_rollout.shape[0])
                
    #             goals = eval_rollout["next", "goal"]
    #             distances = torch.hypot(goals[..., 0], goals[..., 1])
    #             min_distance = distances.min().item()
    #             final_goal_dist = distances[-1].item()
                
    #             terminated = bool(eval_rollout["next", "terminated"][-1].item())
    #             truncated = bool(eval_rollout["next", "truncated"][-1].item())
    #             last_step_reward = eval_rollout["next", "reward"][-1].item()
                
    #             if terminated:
    #                 if last_step_reward < -100:
    #                     crashes += 1
    #                 else:
    #                     successes += 1
    #             elif truncated:
    #                 timeouts += 1
    #             else:
    #                 if min_distance < GOAL_DISTANCE:
    #                     successes += 1
    #                 else:
    #                     timeouts += 1
            
    #         collector.reset()
            
    #         eval_reward = np.mean(eval_rewards)
    #         episode_length = np.mean(eval_lengths)
            
    #         logger.log_scalar("eval/total_reward", eval_reward, step=total_frames)
    #         logger.log_scalar("eval/episode_length", episode_length, step=total_frames)
    #         logger.log_scalar("eval/success_rate", successes / 10.0, step=total_frames)
    #         logger.log_scalar("eval/crash_rate", crashes / 10.0, step=total_frames)
    #         logger.log_scalar("eval/timeout_rate", timeouts / 10.0, step=total_frames)

    #         print(
    #             f"\nStep: {total_frames} | Eval Reward: {eval_reward:.2f} | Avg Length: {episode_length:.1f}"
    #             f" | Success: {successes}/10 | Crash: {crashes}/10 | Timeout: {timeouts}/10"
    #         )
    #         # print(
    #         #     f"\nStep: {total_frames} | Eval Reward: {eval_reward:.2f} | Avg Length: {episode_length:.1f}"
    #         #     f" | Success: {successes}/10 | Crash: {crashes}/10 | Timeout: {timeouts}/10"
    #         # )
    if total_frames % 20_000 == 0:
        torch.save(actor.state_dict(), f"unreal_{total_frames}.pth")            
    
    pbar.update(current_frames)

pbar.close()