import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm

from torchrl.envs import GymWrapper, ParallelEnv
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

OBS_DIM = 5 #[theta, rel_goal_x, rel_goal_y, obs_x, obs_y]
ACTION_DIM = 2 #[v, omega]
NUM_ENVS = 4

def make_env():
    return GymWrapper(UnicycleSimulator(dt=0.1))

if __name__ == '__main__':
    train_env = ParallelEnv(num_workers=NUM_ENVS, create_env_fn=make_env)
    eval_env = make_env()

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
        train_env,
        actor,
        frames_per_batch=200 * NUM_ENVS,
        total_frames=100_000 * NUM_ENVS,
        init_random_frames=1000 * NUM_ENVS,
    )

    logger = TensorboardLogger(exp_name="static_obstacle_v4")

    optimizer_actor = torch.optim.Adam(loss_module.actor_network_params.flatten_keys().values(), lr=3e-4)
    optimizer_critic = torch.optim.Adam(loss_module.qvalue_network_params.flatten_keys().values(), lr=3e-4)
    optimizer_alpha = torch.optim.Adam([loss_module.log_alpha], lr=3e-4)

    pbar = tqdm(total=100_000 * NUM_ENVS)
    updates_per_batch = 10
    eval_interval = 2000 * NUM_ENVS

    for i, batch in enumerate(collector):
        current_frames = batch.numel()
        total_frames = i * 200 * NUM_ENVS
        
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
            with set_exploration_type(ExplorationType.MODE), torch.no_grad():
                eval_rewards = []
                successes = 0  
                crashes = 0    
                timeouts = 0   
                
                for _ in range(10):
                    eval_rollout = eval_env.rollout(max_steps=1000, policy=actor)
                    eval_reward = eval_rollout["next", "reward"].sum().item()
                    eval_rewards.append(eval_reward)
                    
                    terminated = eval_rollout["next", "terminated"][-1].item()
                    truncated = eval_rollout["next", "truncated"][-1].item()
                    
                    if terminated:
                        obs = eval_rollout["next", "observation"][-1]
                        goal_x = obs[1].item()
                        goal_y = obs[2].item()
                        obs_x = obs[3].item()
                        obs_y = obs[4].item()
                        
                        distance_to_goal = np.hypot(goal_x, goal_y)
                        distance_to_obstacle = np.hypot(obs_x, obs_y)
                        
                        if distance_to_obstacle < 0.5:  # crash
                            crashes += 1
                        elif distance_to_goal < 0.1:  # goal reached
                            successes += 1
                    elif truncated:
                        timeouts += 1
                
                eval_reward = np.mean(eval_rewards)
                episode_length = eval_rollout.shape[0]
                
                logger.log_scalar("eval/total_reward", eval_reward, step=total_frames)
                logger.log_scalar("eval/episode_length", episode_length, step=total_frames)
                logger.log_scalar("eval/success_rate", successes / 10, step=total_frames)
                logger.log_scalar("eval/crash_rate", crashes / 10, step=total_frames)
                logger.log_scalar("eval/timeout_rate", timeouts / 10, step=total_frames)
                
                print(f"\nStep: {total_frames} | Eval Reward: {eval_reward:.2f} | Length: {episode_length}")
                print(f"  Success: {successes}/10 | Crash: {crashes}/10 | Timeout: {timeouts}/10")
                
        pbar.update(current_frames)

    train_env.close()
    eval_env.close()
    pbar.close()

    torch.save(actor.state_dict(), "static_obstacle.pth")
    print("Training complete. Model saved to static_obstacle.pth")