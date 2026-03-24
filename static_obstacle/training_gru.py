import torch
import torch.nn as nn
import numpy as np
import re
from pathlib import Path
from tqdm import tqdm

# Added TransformedEnv and TensorDictPrimer to handle hidden states automatically
from torchrl.envs import GymWrapper, TransformedEnv, TensorDictPrimer
from torchrl.envs.utils import set_exploration_type, ExplorationType
from torchrl.modules import NormalParamExtractor, TanhNormal, ProbabilisticActor
from tensordict.nn import TensorDictModule
from torchrl.objectives import SACLoss, SoftUpdate
from torchrl.collectors import SyncDataCollector
from torchrl.data import ReplayBuffer, LazyMemmapStorage
from torchrl.data.replay_buffers.samplers import RandomSampler
from torchrl.record.loggers.tensorboard import TensorboardLogger

from uni_simulator import UnicycleSimulator

OBS_DIM = 4 #[rel_goal_x, rel_goal_y, rel_obs_x, rel_obs_y]
ACTION_DIM = 2 #[v, omega]
COLLISION_DISTANCE = 0.3
HIDDEN_DIM = 128 # Size of the GRU hidden state

class ActorNetwork(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.feature = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, hidden_dim)
        )
        # GRUCell handles step-by-step logic perfectly for naive recurrent SAC
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 2 * action_dim),
            NormalParamExtractor() 
        )

    def forward(self, obs, rnn_state):
        # Support unbatched inference gracefully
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

class CriticNetwork(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.feature = nn.Sequential(
            nn.Linear(obs_dim + action_dim, 256),
            nn.ReLU(),
            nn.Linear(256, hidden_dim)
        )
        self.gru = nn.GRUCell(hidden_dim, hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self, obs, action, rnn_state):
        is_unbatched = obs.dim() == 1
        if is_unbatched:
            obs = obs.unsqueeze(0)
            action = action.unsqueeze(0)
            rnn_state = rnn_state.unsqueeze(0)
            
        x = torch.cat([obs, action], dim=-1)
        feat = self.feature(x)
        next_rnn_state = self.gru(feat, rnn_state)
        q_val = self.head(next_rnn_state)
        
        if is_unbatched:
            q_val = q_val.squeeze(0)
            next_rnn_state = next_rnn_state.squeeze(0)
            
        return q_val, next_rnn_state

def get_next_exp_name(log_root="tb_logs", prefix="static_obstacle_gru_v"):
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

# Wrap environments with TensorDictPrimer to auto-initialize recurrent states to zero on reset
primer = TensorDictPrimer(
    recurrent_state_a=torch.zeros(HIDDEN_DIM, dtype=torch.float32),
    recurrent_state_c=torch.zeros(HIDDEN_DIM, dtype=torch.float32)
)

env = TransformedEnv(GymWrapper(UnicycleSimulator()), primer)
eval_env = TransformedEnv(GymWrapper(UnicycleSimulator()), primer)

# Notice the updated in_keys and out_keys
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

critic_module = TensorDictModule(
    CriticNetwork(obs_dim=OBS_DIM, action_dim=ACTION_DIM, hidden_dim=HIDDEN_DIM),
    in_keys=["observation", "action", "recurrent_state_c"],
    out_keys=["state_action_value", ("next", "recurrent_state_c")]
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

torch.save(actor.state_dict(), "static_obstacle_gru.pth")
print("Training complete. Model saved to static_obstacle_gru.pth")