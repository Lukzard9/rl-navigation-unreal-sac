import torch
import torch.nn as nn
import numpy as np
import re
from pathlib import Path
from tqdm import tqdm

from torchrl.envs import GymWrapper
from torchrl.envs.utils import set_exploration_type, ExplorationType
from torchrl.modules import NormalParamExtractor, TanhNormal, ProbabilisticActor
from tensordict.nn import TensorDictModule
from torchrl.objectives import SACLoss, SoftUpdate
from torchrl.collectors import SyncDataCollector
from torchrl.data import ReplayBuffer, LazyMemmapStorage
from torchrl.data.replay_buffers.samplers import RandomSampler
from torchrl.record.loggers.tensorboard import TensorboardLogger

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

class CriticNetwork(nn.Module):
    def __init__(self, obs_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + action_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )
    def forward(self, obs, action):
        x = torch.cat([obs, action], dim=-1)
        return self.net(x)

OBS_DIM = 4 #[rel_goal_x, rel_goal_y, rel_obs_x, rel_obs_y]
ACTION_DIM = 2 #[v, omega]
COLLISION_DISTANCE = 0.6  # 2 * obstacle_radius in UnicycleSimulator


def get_next_exp_name(log_root="tb_logs", prefix="static_obstacle_v"):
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

env = GymWrapper(UnicycleSimulator()) 
eval_env = GymWrapper(UnicycleSimulator())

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

critic_module = TensorDictModule(
    CriticNetwork(obs_dim=OBS_DIM, action_dim=ACTION_DIM),
    in_keys=["observation", "action"],
    out_keys=["state_action_value"]
)

loss_module = SACLoss(
    actor_network=actor,
    qvalue_network=critic_module,
    num_qvalue_nets=2,
    loss_function="smooth_l1",
    target_entropy=-2.0
)

target_updater = SoftUpdate(loss_module, eps=0.99)

replay_buffer = ReplayBuffer(
    storage=LazyMemmapStorage(max_size=1_000_000),
    sampler=RandomSampler(),
    batch_size=256
)

collector = SyncDataCollector(
    env,
    actor,
    frames_per_batch=200,
    total_frames=150_000,
    init_random_frames=1000, 
)

exp_name = get_next_exp_name()
logger = TensorboardLogger(exp_name=exp_name)
print(f"TensorBoard run name: {exp_name}")

optimizer_actor = torch.optim.Adam(loss_module.actor_network_params.flatten_keys().values(), lr=3e-4)
optimizer_critic = torch.optim.Adam(loss_module.qvalue_network_params.flatten_keys().values(), lr=3e-4)
optimizer_alpha = torch.optim.Adam([loss_module.log_alpha], lr=3e-4)

pbar = tqdm(total=150_000)
updates_per_batch = 10
eval_interval = 2500

for i, batch in enumerate(collector):
    current_frames = batch.numel()
    total_frames = i * 200
    
    replay_buffer.extend(batch)
    
    if len(replay_buffer) >= 1_000:
        for _ in range(updates_per_batch):
            sampled_tensordict = replay_buffer.sample()
            loss_dict = loss_module(sampled_tensordict)
            
            optimizer_critic.zero_grad()
            optimizer_actor.zero_grad()
            optimizer_alpha.zero_grad()
            
            total_loss = loss_dict["loss_qvalue"] + loss_dict["loss_actor"] + loss_dict["loss_alpha"]
            total_loss.backward()
            
            optimizer_critic.step()
            optimizer_actor.step()
            optimizer_alpha.step()
            
            target_updater.step()
            
            logger.log_scalar("loss/actor", loss_dict["loss_actor"].item(), step=total_frames)
            logger.log_scalar("loss/critic", loss_dict["loss_qvalue"].item(), step=total_frames)
            logger.log_scalar("loss/alpha", loss_dict["loss_alpha"].item(), step=total_frames)

    # Evaluation
    if total_frames > 0 and total_frames % eval_interval == 0:
        with set_exploration_type(ExplorationType.DETERMINISTIC), torch.no_grad():
            eval_rewards = []
            eval_lengths = []
            successes = 0
            crashes = 0
            timeouts = 0
            for _ in range(10):
                eval_rollout = eval_env.rollout(max_steps=1000, policy=actor)
                eval_reward = eval_rollout["next", "reward"].sum().item()
                eval_rewards.append(eval_reward)
                eval_lengths.append(eval_rollout.shape[0])
                
                observations = eval_rollout["next", "observation"]
                goal_x_vals = observations[:, 0]
                goal_y_vals = observations[:, 1]
                obs_x_vals = observations[:, 2]
                obs_y_vals = observations[:, 3]
                distances = np.hypot(goal_x_vals, goal_y_vals)
                obstacle_distances = np.hypot(obs_x_vals, obs_y_vals)
                min_distance = distances.min().item()
                terminated = eval_rollout["next", "terminated"][-1].item()
                truncated = eval_rollout["next", "truncated"][-1].item()
                crashed = bool(terminated and obstacle_distances[-1].item() < COLLISION_DISTANCE)
                
                if crashed:
                    crashes += 1
                elif min_distance < 0.1:
                    successes += 1
                elif truncated:
                    timeouts += 1
            
            eval_reward = np.mean(eval_rewards)
            episode_length = np.mean(eval_lengths)
            failures = crashes + timeouts
            
            logger.log_scalar("eval/total_reward", eval_reward, step=total_frames)
            logger.log_scalar("eval/episode_length", episode_length, step=total_frames)
            logger.log_scalar("eval/success_rate", successes / 10, step=total_frames)
            logger.log_scalar("eval/crash_rate", crashes / 10, step=total_frames)
            logger.log_scalar("eval/timeout_rate", timeouts / 10, step=total_frames)
            logger.log_scalar("eval/failure_rate", failures / 10, step=total_frames)
            print(
                f"\nStep: {total_frames} | Eval Reward: {eval_reward:.2f} | Avg Length: {episode_length:.1f}"
                f" | Success: {successes}/10 | Crash: {crashes}/10 | Timeout: {timeouts}/10"
            )
            
    pbar.update(current_frames)

pbar.close()

torch.save(actor.state_dict(), "static_obstacle.pth")
print("Training complete. Model saved to static_obstacle.pth")