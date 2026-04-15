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

from ackermann_simulator import AckermannSimulator

# ENVIRONMENT PARAMS
OBS_DIM = 4 #[rel_goal_x, rel_goal_y, rel_obs_x, rel_obs_y]
ACTION_DIM = 2 #[v, omega]
COLLISION_DISTANCE = 9.0
GOAL_DISTANCE = 2.5

# NETWORK PARAMS
HIDDEN_DIM = 256 # Size of the GRU hidden state

# TRAINING PARAMS
TOTAL_FRAMES = 3_000_000
FRAMES_PER_BATCH = 1000
INIT_RANDOM_FRAMES = 2000
UPDATES_PER_BATCH = 20
EVAL_INTERVAL = 100_000

# REPLAY BUFFER PARAMS
BUFFER_SIZE = 1_000_000
BATCH_SIZE = 2048
SEQ_LEN = 16
BURN_IN_LEN = 10

# ALGORITHM PARAMS
GAMMA = 0.96
TAU = 0.99 # Soft update
TARGET_ENTROPY = -2.0
LR_ACTOR = 3e-4
LR_CRITIC = 3e-5
LR_ALPHA = 3e-4

class ActorFeatureExtractor(nn.Module):
    def __init__(self, obs_dim, hidden_dim=HIDDEN_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
    def forward(self, obs):
        return self.net(obs)

class ActorHead(nn.Module):
    def __init__(self, hidden_dim=HIDDEN_DIM, action_dim=ACTION_DIM):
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
    def __init__(self, obs_dim=OBS_DIM, action_dim=ACTION_DIM, hidden_dim=HIDDEN_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + action_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
    def forward(self, obs, action):
        return self.net(torch.cat([obs, action], dim=-1))

class CriticHead(nn.Module):
    def __init__(self, hidden_dim=HIDDEN_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )
    def forward(self, features):
        return self.net(features)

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

primer = TensorDictPrimer(
    recurrent_state_a=UnboundedContinuous(shape=(1, HIDDEN_DIM), dtype=torch.float32),
    recurrent_state_c=UnboundedContinuous(shape=(1, HIDDEN_DIM), dtype=torch.float32)
)

env = TransformedEnv(
    GymWrapper(AckermannSimulator()), 
    InitTracker(),
    primer
)

eval_env = TransformedEnv(
    GymWrapper(AckermannSimulator()), 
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
        CriticFeatureExtractor(OBS_DIM, ACTION_DIM, HIDDEN_DIM), 
        in_keys=["observation", "action"], out_keys=["critic_features"]
    ),
    GRUModule(
        input_size=HIDDEN_DIM, hidden_size=HIDDEN_DIM, 
        in_keys=["critic_features", "recurrent_state_c"], 
        out_keys=["critic_features", ("next", "recurrent_state_c")]
    ),
    TensorDictModule(
        CriticHead(HIDDEN_DIM), 
        in_keys=["critic_features"], out_keys=["state_action_value"]
    )
)

loss_module = SACLoss(
    actor_network=actor,
    qvalue_network=critic_module,
    num_qvalue_nets=2,
    loss_function="smooth_l1",
    target_entropy=TARGET_ENTROPY,
    deactivate_vmap=True
)
loss_module.make_value_estimator(gamma=GAMMA)

target_updater = SoftUpdate(loss_module, eps=TAU)

replay_buffer = ReplayBuffer(
    storage=LazyMemmapStorage(max_size=BUFFER_SIZE),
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
)

exp_name = get_next_exp_name()
logger = TensorboardLogger(exp_name=exp_name)
print(f"TensorBoard run name: {exp_name}")

optimizer_actor = torch.optim.Adam(loss_module.actor_network_params.flatten_keys().values(), lr=LR_ACTOR)
optimizer_critic = torch.optim.Adam(loss_module.qvalue_network_params.flatten_keys().values(), lr=LR_CRITIC)
optimizer_alpha = torch.optim.Adam([loss_module.log_alpha], lr=LR_ALPHA)

total_batches = TOTAL_FRAMES // FRAMES_PER_BATCH
total_updates = total_batches * UPDATES_PER_BATCH

# scheduler_actor = CosineAnnealingLR(optimizer_actor, T_max=total_updates, eta_min=1e-5)
# scheduler_critic = CosineAnnealingLR(optimizer_critic, T_max=total_updates, eta_min=1e-5)
# scheduler_alpha = CosineAnnealingLR(optimizer_alpha, T_max=total_updates, eta_min=1e-5)

# scheduler_actor = CosineAnnealingWarmRestarts(optimizer_actor, T_0=total_updates//2, eta_min=1e-5)
# scheduler_critic = CosineAnnealingWarmRestarts(optimizer_critic, T_0=total_updates//2, eta_min=1e-5)
# scheduler_alpha = CosineAnnealingWarmRestarts(optimizer_alpha, T_0=total_updates//2, eta_min=1e-5)

pbar = tqdm(total=TOTAL_FRAMES)
updates_per_batch = UPDATES_PER_BATCH
eval_interval = EVAL_INTERVAL
total_frames = 0

for i, batch in enumerate(collector):
    current_frames = batch.numel()
    total_frames += current_frames
    
    replay_buffer.extend(batch)
    
    if len(replay_buffer) >= 1_000:
        for _ in range(updates_per_batch):
            
            # Sample a sequence batch from the replay buffer
            sampled_batch = replay_buffer.sample()
            
            # Reshape from 1D [batch_size] to 2D [num_sequences, seq_len]
            sampled_batch = sampled_batch.reshape(-1, SEQ_LEN)
            
            # Split the batch into burn-in and training sequences
            burn_in_td = sampled_batch[:, :BURN_IN_LEN]
            train_td = sampled_batch[:, BURN_IN_LEN:]
            
            # Unroll the burn-in phase without gradients to acquire fresh recurrent states
            with torch.no_grad():
                actor_module(burn_in_td)
                critic_module(burn_in_td)
            
            # Initialize recurrent states for train_td and inject burn-in outputs
            b_size, train_len = train_td.shape
            
            # Create zeroed tensors for the sequence (matching the shape expected by GRUModule)
            rs_a = torch.zeros(b_size, train_len, 1, HIDDEN_DIM, device=sampled_batch.device)
            rs_c = torch.zeros(b_size, train_len, 1, HIDDEN_DIM, device=sampled_batch.device)
            
            # Inject the final hidden states from the burn-in phase to step 0
            rs_a[:, 0] = burn_in_td["next", "recurrent_state_a"][:, -1].clone()
            rs_c[:, 0] = burn_in_td["next", "recurrent_state_c"][:, -1].clone()
            
            # Set them into the TensorDict
            train_td.set("recurrent_state_a", rs_a)
            train_td.set("recurrent_state_c", rs_c)

            # Compute the SAC loss strictly on the training sequence
            loss_dict = loss_module(train_td)

            optimizer_critic.zero_grad()
            optimizer_actor.zero_grad()
            optimizer_alpha.zero_grad()
            
            total_loss = loss_dict["loss_qvalue"] + loss_dict["loss_actor"] + loss_dict["loss_alpha"]
            total_loss.backward()
            
            torch.nn.utils.clip_grad_norm_(loss_module.parameters(), max_norm=1.0)
            
            optimizer_critic.step()
            optimizer_actor.step()
            optimizer_alpha.step()

            # scheduler_critic.step()
            # scheduler_actor.step()
            # scheduler_alpha.step()
            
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
                
                distances = torch.hypot(goal_x_vals, goal_y_vals)
                obstacle_distances = torch.hypot(obs_x_vals, obs_y_vals)
                min_distance = distances.min().item()
                
                terminated = eval_rollout["next", "terminated"][-1].item()
                truncated = eval_rollout["next", "truncated"][-1].item()
                crashed = bool(terminated)
                
                if crashed:
                    crashes += 1
                elif min_distance < GOAL_DISTANCE: # slightly relaxed due to noise (scaled from 0.15)
                    successes += 1
                else: # Any remaining non-crashed episodes are considered timeouts since they didn't succeed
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
    if total_frames % 100_000 == 0:
        torch.save(actor.state_dict(), f"ackerman_noise_{total_frames}.pth")            
    pbar.update(current_frames)

pbar.close()

# torch.save(actor.state_dict(), "ackerman_noise.pth")
# print("Training complete. Model saved to ackerman_noise.pth")