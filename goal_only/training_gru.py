import torch
import torch.nn as nn
import numpy as np
import re
from pathlib import Path
from tqdm import tqdm

from torchrl.data import UnboundedContinuous
from torchrl.envs import GymWrapper, TransformedEnv, TensorDictPrimer, InitTracker
from torchrl.envs.utils import set_exploration_type, ExplorationType
from torchrl.modules import NormalParamExtractor, TanhNormal, ProbabilisticActor, GRUModule
from tensordict.nn import TensorDictModule, TensorDictSequential
from torchrl.objectives import SACLoss, SoftUpdate
from torchrl.collectors import Collector
from torchrl.data import ReplayBuffer, LazyMemmapStorage
from torchrl.data.replay_buffers.samplers import SliceSampler
from torchrl.record.loggers.tensorboard import TensorboardLogger
from torch.optim.lr_scheduler import CosineAnnealingLR

from uni_simulator import UnicycleSimulator

OBS_DIM = 2 #[rel_goal_x, rel_goal_y]
ACTION_DIM = 2 #[v, omega]
HIDDEN_DIM = 128 # Size of the GRU hidden state
SEQ_LEN = 16
BURN_IN_LEN = 8

class ActorFeatureExtractor(nn.Module):
    def __init__(self, obs_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, hidden_dim)
        )
    def forward(self, obs):
        return self.net(obs)

class ActorHead(nn.Module):
    def __init__(self, hidden_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 2 * action_dim),
            NormalParamExtractor(scale_lb=1e-4) 
        )
    def forward(self, features):
        return self.net(features)

class CriticFeatureExtractor(nn.Module):
    def __init__(self, obs_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, hidden_dim)
        )
    def forward(self, obs):
        return self.net(obs)

class CriticHead(nn.Module):
    def __init__(self, hidden_dim, action_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim + action_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )
    def forward(self, features, action):
        return self.net(torch.cat([features, action], dim=-1))

def get_next_exp_name(log_root="tb_logs", prefix="goal_only_gru_v"):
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

primer = TensorDictPrimer(
    recurrent_state_a=UnboundedContinuous(shape=(1, HIDDEN_DIM), dtype=torch.float32),
    recurrent_state_c=UnboundedContinuous(shape=(1, HIDDEN_DIM), dtype=torch.float32)
)

env = TransformedEnv(
    GymWrapper(UnicycleSimulator()), 
    InitTracker(),
    primer
)

eval_env = TransformedEnv(
    GymWrapper(UnicycleSimulator()), 
    InitTracker(),
    primer.clone()
)

actor_module = TensorDictSequential(
    TensorDictModule(
        ActorFeatureExtractor(OBS_DIM, HIDDEN_DIM), 
        in_keys=["observation"], out_keys=["actor_features"]
    ),
    GRUModule(
        input_size=HIDDEN_DIM, hidden_size=HIDDEN_DIM, 
        in_keys=["actor_features", "recurrent_state_a"], 
        out_keys=["actor_features", ("next", "recurrent_state_a")]
    ),
    TensorDictModule(
        ActorHead(HIDDEN_DIM, ACTION_DIM), 
        in_keys=["actor_features"], out_keys=["loc", "scale"]
    )
)

actor = ProbabilisticActor(
    module=actor_module,
    in_keys=["loc", "scale"],
    out_keys=["action"],
    distribution_class=TanhNormal,
    default_interaction_type=ExplorationType.RANDOM
)

critic_module = TensorDictSequential(
    TensorDictModule(
        CriticFeatureExtractor(OBS_DIM, HIDDEN_DIM), 
        in_keys=["observation"], out_keys=["critic_features"]
    ),
    GRUModule(
        input_size=HIDDEN_DIM, hidden_size=HIDDEN_DIM, 
        in_keys=["critic_features", "recurrent_state_c"], 
        out_keys=["critic_features", ("next", "recurrent_state_c")]
    ),
    TensorDictModule(
        CriticHead(HIDDEN_DIM, ACTION_DIM), 
        in_keys=["critic_features", "action"], out_keys=["state_action_value"]
    )
)

loss_module = SACLoss(
    actor_network=actor,
    qvalue_network=critic_module,
    num_qvalue_nets=2,
    loss_function="smooth_l1",
    target_entropy=-4.0,
    deactivate_vmap=True
)

target_updater = SoftUpdate(loss_module, eps=0.99)

replay_buffer = ReplayBuffer(
    storage=LazyMemmapStorage(max_size=1_000_000),
    sampler=SliceSampler(
        slice_len=SEQ_LEN,
        end_key=("next", "terminated"),
        truncated_key=("next", "truncated"),
        strict_length=True 
    ),
    batch_size=1024
)

collector = Collector(
    env,
    actor,
    frames_per_batch=200,
    total_frames=100_000,
    init_random_frames=1000, 
)

exp_name = get_next_exp_name()
logger = TensorboardLogger(exp_name=exp_name)
print(f"TensorBoard run name: {exp_name}")

optimizer_actor = torch.optim.Adam(loss_module.actor_network_params.flatten_keys().values(), lr=3e-4)
optimizer_critic = torch.optim.Adam(loss_module.qvalue_network_params.flatten_keys().values(), lr=3e-4)
optimizer_alpha = torch.optim.Adam([loss_module.log_alpha], lr=3e-4)

total_batches = 100_000 // 200 # total_frames // frames_per_batch
total_updates = total_batches * 10 # x * updates_per_batch

scheduler_actor = CosineAnnealingLR(optimizer_actor, T_max=total_updates, eta_min=1e-5)
scheduler_critic = CosineAnnealingLR(optimizer_critic, T_max=total_updates, eta_min=1e-5)
scheduler_alpha = CosineAnnealingLR(optimizer_alpha, T_max=total_updates, eta_min=1e-5)

pbar = tqdm(total=100_000)
updates_per_batch = 20
eval_interval = 2500
total_frames = 0

for i, batch in enumerate(collector):
    current_frames = batch.numel()
    total_frames += current_frames
    
    replay_buffer.extend(batch)
    
    if len(replay_buffer) >= 1_000:
        for _ in range(updates_per_batch):
            sampled_tensordict = replay_buffer.sample()
            sampled_tensordict = sampled_tensordict.reshape(-1, SEQ_LEN)
            batch_size = sampled_tensordict.shape[0]

            # Split into Burn-in and Training sequences
            burn_in_td = sampled_tensordict[:, :BURN_IN_LEN]
            train_td = sampled_tensordict[:, BURN_IN_LEN:]

            initial_state_a = torch.zeros(batch_size, 1, HIDDEN_DIM, device=sampled_tensordict.device)
            initial_state_c = torch.zeros(batch_size, 1, HIDDEN_DIM, device=sampled_tensordict.device)
            burn_in_td[:, 0]["recurrent_state_a"] = initial_state_a
            burn_in_td[:, 0]["recurrent_state_c"] = initial_state_c

            with torch.no_grad():
                actor(burn_in_td)
                critic_module(burn_in_td)

            train_td[:, 0]["recurrent_state_a"] = burn_in_td[:, -1]["next", "recurrent_state_a"]
            train_td[:, 0]["recurrent_state_c"] = burn_in_td[:, -1]["next", "recurrent_state_c"]

            loss_dict = loss_module(train_td)
            
            optimizer_critic.zero_grad()
            optimizer_actor.zero_grad()
            optimizer_alpha.zero_grad()
            
            total_loss = loss_dict["loss_qvalue"] + loss_dict["loss_actor"] + loss_dict["loss_alpha"]
            total_loss.backward()
            
            # Gradient clipping to stabilize GRU training
            torch.nn.utils.clip_grad_norm_(loss_module.parameters(), max_norm=1.0)
            
            optimizer_critic.step()
            optimizer_actor.step()
            optimizer_alpha.step()

            scheduler_critic.step()
            scheduler_actor.step()
            scheduler_alpha.step()
            
            target_updater.step()
            
            logger.log_scalar("loss/actor", loss_dict["loss_actor"].item(), step=total_frames)
            logger.log_scalar("loss/critic", loss_dict["loss_qvalue"].item(), step=total_frames)
            logger.log_scalar("loss/alpha", loss_dict["loss_alpha"].item(), step=total_frames)
            logger.log_scalar("lr/actor_lr", scheduler_actor.get_last_lr()[0], step=total_frames)
            logger.log_scalar("lr/critic_lr", scheduler_critic.get_last_lr()[0], step=total_frames)
            logger.log_scalar("lr/alpha_lr", scheduler_alpha.get_last_lr()[0], step=total_frames)

    # Evaluation
    if total_frames > 0 and total_frames % eval_interval == 0:
        with set_exploration_type(ExplorationType.DETERMINISTIC), torch.no_grad():
            eval_rewards = []
            eval_lengths = []
            successes = 0
            for _ in range(10):
                eval_rollout = eval_env.rollout(max_steps=1000, policy=actor)
                eval_reward = eval_rollout["next", "reward"].sum().item()
                eval_rewards.append(eval_reward)
                eval_lengths.append(eval_rollout.shape[0])
                
                observations = eval_rollout["next", "observation"]
                goal_x_vals = observations[:, 0]
                goal_y_vals = observations[:, 1]
                
                distances = torch.hypot(goal_x_vals, goal_y_vals)
                min_distance = distances.min().item()
                
                if min_distance < 0.1:
                    successes += 1
            
            eval_reward = np.mean(eval_rewards)
            episode_length = np.mean(eval_lengths)
            
            logger.log_scalar("eval/total_reward", eval_reward, step=total_frames)
            logger.log_scalar("eval/episode_length", episode_length, step=total_frames)
            logger.log_scalar("eval/success_rate", successes / 10, step=total_frames)
            print(f"\nStep: {total_frames} | Eval Reward: {eval_reward:.2f} | Avg Length: {episode_length:.1f} | Success: {successes}/10")        
    pbar.update(current_frames)

pbar.close()

torch.save(actor.state_dict(), "goal_only_gru.pth")
print("Training complete. Model saved to goal_only_gru.pth")