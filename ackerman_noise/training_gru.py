import torch
import torch.nn as nn
import numpy as np
import re
from pathlib import Path
from tqdm import tqdm

from tensordict.nn import TensorDictModule, TensorDictSequential
from tensordict import TensorDictBase

from torchrl.envs import GymWrapper, TransformedEnv, InitTracker
from torchrl.envs.utils import set_exploration_type, ExplorationType
from torchrl.envs.transforms import BurnInTransform, Transform
from torchrl.modules import NormalParamExtractor, TanhNormal, ProbabilisticActor, GRUModule, set_recurrent_mode
from torchrl.objectives import SACLoss, SoftUpdate
from torchrl.collectors import Collector
from torchrl.data import ReplayBuffer, LazyMemmapStorage
from torchrl.data.replay_buffers.samplers import SliceSampler
from torchrl.record.loggers.tensorboard import TensorboardLogger

from ackermann_simulator import AckermannSimulator

# ENVIRONMENT PARAMS
OBS_DIM = 8 #[rel_goal_x, rel_goal_y, rel_obs_x, rel_obs_y, rel_obs2_x, rel_obs2_y, rel_obs3_x, rel_obs3_y]
ACTION_DIM = 2 #[v, omega]
COLLISION_DISTANCE = 5.0
GOAL_DISTANCE = 2.5

# NETWORK PARAMS
HIDDEN_DIM = 256 # Size of the GRU hidden state
GRU_LAYERS = 2

# TRAINING PARAMS
TOTAL_FRAMES = 3_000_000
FRAMES_PER_BATCH = 1000
INIT_RANDOM_FRAMES = 2000
UPDATES_PER_BATCH = 20
EVAL_INTERVAL = 25_000

# REPLAY BUFFER PARAMS
BUFFER_SIZE = 1_000_000
BATCH_SIZE = 2048
SEQ_LEN = 32
BURN_IN_LEN = 10

# ALGORITHM PARAMS
GAMMA = 0.99
EPS = 0.99 # Soft update
TARGET_ENTROPY = -2.0
LR_ACTOR = 3e-4
LR_CRITIC = 3e-4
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
    def __init__(self, obs_dim=OBS_DIM, hidden_dim=HIDDEN_DIM):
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

class CriticHead(nn.Module):
    def __init__(self, hidden_dim=HIDDEN_DIM, action_dim=ACTION_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim + action_dim, 256),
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
        ActorFeatureExtractor(OBS_DIM, HIDDEN_DIM), 
        in_keys=["observation"], out_keys=["actor_features"]
    ),
    actor_gru,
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

critic_gru = GRUModule(
        input_size=HIDDEN_DIM, hidden_size=HIDDEN_DIM, 
        num_layers=GRU_LAYERS,
        in_keys=["critic_features", "recurrent_state_c"], 
        out_keys=["critic_features", ("next", "recurrent_state_c")]
)

critic_module = TensorDictSequential(
    TensorDictModule(
        CriticFeatureExtractor(OBS_DIM, HIDDEN_DIM), 
        in_keys=["observation"], out_keys=["critic_features"]
    ),
    critic_gru,
    TensorDictModule(
        CriticHead(HIDDEN_DIM, ACTION_DIM), 
        in_keys=["critic_features", "action"], out_keys=["state_action_value"]
    )
)

env = TransformedEnv(
    GymWrapper(AckermannSimulator()), 
    InitTracker()
)
env.append_transform(actor_gru.make_tensordict_primer())
env.append_transform(critic_gru.make_tensordict_primer())

eval_env = TransformedEnv(
    GymWrapper(AckermannSimulator()), 
    InitTracker()
)
eval_env.append_transform(actor_gru.make_tensordict_primer())
eval_env.append_transform(critic_gru.make_tensordict_primer())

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
    """Reshapes the 1D SliceSampler output into a 2D [Batch, Time] TensorDict."""
    def __init__(self, batch_size, seq_len):
        super().__init__()
        self.b = batch_size // seq_len
        self.t = seq_len

    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        return tensordict.view(self.b, self.t)

replay_buffer = ReplayBuffer(
    storage=LazyMemmapStorage(max_size=BUFFER_SIZE, scratch_dir="/mnt/c/Users/User/Desktop/scratch_storage/"),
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
    init_random_frames=INIT_RANDOM_FRAMES
)

loss = SACLoss(
    actor_network=actor,
    qvalue_network=critic_module,
    num_qvalue_nets=2,
    loss_function="smooth_l1",
    target_entropy=TARGET_ENTROPY,
    deactivate_vmap=True
)
loss.make_value_estimator(gamma=GAMMA)

target_updater = SoftUpdate(loss, eps=EPS)

optimizer_actor = torch.optim.Adam(loss.actor_network_params.flatten_keys().values(), lr=LR_ACTOR)
optimizer_critic = torch.optim.Adam(loss.qvalue_network_params.flatten_keys().values(), lr=LR_CRITIC)
optimizer_alpha = torch.optim.Adam([loss.log_alpha], lr=LR_ALPHA)

total_batches = TOTAL_FRAMES // FRAMES_PER_BATCH
total_updates = total_batches * UPDATES_PER_BATCH

pbar = tqdm(total=TOTAL_FRAMES)
eval_interval = EVAL_INTERVAL
next_eval_frame = eval_interval
total_frames = 0

debug_printed = False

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

# def inspect_tensordict(td, name="TensorDict"):
#     print(f"\n{'='*20} INSPECTING: {name} {'='*20}")
#     print(f"Global Batch Size: {td.batch_size}")
    
#     for key in td.keys(include_nested=True):
#         val = td.get(key)
#         if isinstance(val, torch.Tensor):
#             has_nan = torch.isnan(val).any().item()
#             has_inf = torch.isinf(val).any().item()
#             shape_str = str(list(val.shape))
            
#             print(f"Key: {str(key):<30} | Shape: {shape_str:<20} | "
#                   f"Min: {val.min().item():>8.3f} | Max: {val.max().item():>8.3f} | "
#                   f"NaN/Inf: {has_nan}/{has_inf}")
#     print("="*60)

for i, batch in enumerate(collector):
    current_frames = batch.numel()
    total_frames += current_frames

    replay_buffer.extend(batch)

    if len(replay_buffer) >= BATCH_SIZE:
        for update_idx in range(UPDATES_PER_BATCH):

            sampled_batch = replay_buffer.sample()

            optimizer_actor.zero_grad()
            optimizer_critic.zero_grad()
            optimizer_alpha.zero_grad()

            # do_debug_print = ((i % 20 == 0 or i == 1) and update_idx == 0)

            # if do_debug_print:
            #     print(f"\n{'=' * 70}\n[DEBUG BATCH {i}] BPTT UNROLLING, FRAME {total_frames}\n{'=' * 70}")
            #     print(f"Sampled global batch size: {sampled_batch.batch_size}")
            #     print("Checking target signal across the sampled sequences (First Sequence)...")
                
            #     seq_obs = sampled_batch["observation"][:SEQ_LEN].cpu().numpy().flatten()
            #     print(f"  Obs sequence [0]: {np.round(seq_obs, 2)}")
                
            #     seq_actions = sampled_batch["action"][:SEQ_LEN].cpu().numpy().flatten()
            #     print(f"  Action sequence [0]: {np.round(seq_actions, 2)}")
                
            #     seq_rewards = sampled_batch["next", "reward"][:SEQ_LEN].cpu().numpy().flatten()
            #     print(f"  Reward sequence [0]: {np.round(seq_rewards, 2)}")

            with set_recurrent_mode(True):
                loss_dict = loss(sampled_batch)

            # if do_debug_print:
            #     # The batch is 1D, so its shape has only 1 element
            #     total_len = sampled_batch.shape[0]
                
            #     print("\n[SAC LOSS COMPUTED ON TRAIN SEQUENCE]")
            #     print(f"  Loss Actor:  {loss_dict['loss_actor'].item():.6f}")
            #     print(f"  Loss Critic: {loss_dict['loss_qvalue'].item():.6f}")
            #     print(f"  Loss Alpha:  {loss_dict['loss_alpha'].item():.6f}")

            #     if ("next", "recurrent_state_a") in sampled_batch.keys(include_nested=True):
            #         next_rs_a = sampled_batch.get(("next", "recurrent_state_a"))
            #         print("  Checking the progression of recurrent states across the training unroll:")
                    
            #         # For a 1D batch, next_rs_a has shape [1200, hidden_dim]. 
            #         # We check the first SEQ_LEN steps.
            #         check_len = min(SEQ_LEN, total_len)
            #         step_means = [next_rs_a[t].abs().mean().item() for t in range(check_len)]
            #         print(f"    Recurrent State A means per step (first seq): {[round(m, 5) for m in step_means]}")

            #         diffs = [(next_rs_a[t] - next_rs_a[t - 1]).abs().mean().item() for t in range(1, check_len)]
            #         print(f"    Mean absolute diffs between adjacent steps (first seq): {[round(d, 5) for d in diffs]}")
            #     else:
            #         print("  WARNING: next recurrent state A not found in sampled_batch after loss_module!")

            total_loss = loss_dict["loss_qvalue"] + loss_dict["loss_actor"] + loss_dict["loss_alpha"]
            total_loss.backward()

            # if do_debug_print:
            #     print("\n[BACKWARD PASS GRADIENTS CHECK]")

            #     def inspect_all_grads(params_dict, name_prefix=""):
            #         grad_norms = {}
            #         for name, p in params_dict.items(True, True):
            #             name_str = str(name)
            #             if p.grad is not None:
            #                 norm = p.grad.norm(2).item()
            #                 has_nan = torch.isnan(p.grad).any().item()
            #                 has_inf = torch.isinf(p.grad).any().item()
            #                 is_zero = norm < 1e-8
            #                 grad_norms[name_str] = {"norm": norm, "nan": has_nan, "inf": has_inf, "zero": is_zero}
            #                 print(
            #                     f"  {name_prefix} {name_str:<40} | norm: {norm:10.5f} | nan: {has_nan} | inf: {has_inf} | zero: {is_zero}")
            #             else:
            #                 print(f"  {name_prefix} {name_str:<40} | NO GRADIENT!")
            #         return grad_norms

            #     print("Actor All Grads:")
            #     actor_gnorms = inspect_all_grads(loss.actor_network_params, "ACT")
            #     print("\nCritic All Grads:")
            #     critic_gnorms = inspect_all_grads(loss.qvalue_network_params, "CRI")
            #     print('=' * 70 + "\n")

            torch.nn.utils.clip_grad_norm_(loss.parameters(), max_norm=1.0)

            optimizer_actor.step()
            optimizer_critic.step()
            optimizer_alpha.step()

            target_updater.step()

            logger.log_scalar("loss/actor", loss_dict["loss_actor"].item(), step=total_frames)
            logger.log_scalar("loss/critic", loss_dict["loss_qvalue"].item(), step=total_frames)
            logger.log_scalar("loss/alpha", loss_dict["loss_alpha"].item(), step=total_frames)
    
    # Evaluation
    if total_frames > 0 and total_frames >= next_eval_frame:
        next_eval_frame += eval_interval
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
                
                # Calculate distances to all 3 obstacles
                obs1_dist = torch.hypot(observations[:, 2], observations[:, 3])
                obs2_dist = torch.hypot(observations[:, 4], observations[:, 5])
                obs3_dist = torch.hypot(observations[:, 6], observations[:, 7])
                
                # Find the closest obstacle distance at the final step of the rollout
                final_min_obs_dist = min(
                    obs1_dist[-1].item(), 
                    obs2_dist[-1].item(), 
                    obs3_dist[-1].item()
                )
                
                distances = torch.hypot(goal_x_vals, goal_y_vals)
                min_distance = distances.min().item()
                final_goal_dist = distances[-1].item()
                
                terminated = bool(eval_rollout["next", "terminated"][-1].item())
                
                if terminated:
                    # Distinguish between the two termination causes based on final positions
                    if final_min_obs_dist < COLLISION_DISTANCE:
                        crashes += 1
                    elif final_goal_dist < GOAL_DISTANCE:
                        successes += 1
                    else:
                        # Fallback for unexpected terminations
                        crashes += 1 
                else:
                    # If it didn't terminate, it timed out
                    # Keep the fallback check in case it somehow reached the goal on the very last step
                    if min_distance < GOAL_DISTANCE:
                        successes += 1
                    else:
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