# Learning to Drive Around Moving Obstacles from RGB-D Images

<p align="center">
  <img src="media/gifs/real_run_2.gif" width="720" alt="Clearpath Warthog driving around a person standing in its path and reaching the goal"><br>
  <em>A policy trained only in Unreal Engine, running on a real Clearpath Warthog and steering around a person in its path (3× speed).</em>
</p>

This is my MSc thesis project. It's an end-to-end deep reinforcement learning system that drives a four-wheeled robot to a goal while avoiding moving obstacles, using nothing but a front RGB-D camera and the relative position of the goal. I trained it entirely in simulation and then ran it on a real robot without any further training.

**At a glance**

- **Task.** Mapless point-to-point navigation with dynamic obstacle avoidance under partial observability.
- **Method.** A recurrent, asymmetric Soft Actor-Critic. The actor processes RGB and depth through CNNs with spatial attention and keeps a GRU memory. The critics see privileged simulator state during training only.
- **Infrastructure.** A Python, C++ and Unreal Engine pipeline that runs 8 agents in parallel, with domain randomization and a reward curriculum.
- **Results.** The policy beats a classical Artificial Potential Fields planner in dynamic scenes. With 9 moving obstacles it succeeds 75% of the time against 56% for the planner, and with 20 it succeeds 56% of the time against 25%.
- **Sim-to-real.** I deployed it on a Clearpath Warthog UGV with a ZED 2i stereo camera. It reached the goal in all three field tests, two of them with a person standing in the way.
- **Stack.** Python, PyTorch, TorchRL, Gymnasium and Unreal Engine.

MSc in Computer and Robotics Engineering, University of Perugia, 110/110 cum laude (2026). The full thesis is [available here](media/Thesis.pdf) (in Italian).

## How it works

The agent learns in a photorealistic Unreal Engine scene where obstacles of random shape, size and material wander between the robot and a goal placed 50 to 65 m away. Python runs the learning loop and the car dynamics, using an Ackermann model with mass, drag and rolling friction. Unreal Engine renders the 224×224 RGB and depth images and reports collisions. Eight agents run in separate, widely spaced copies of the scene, and their traffic is batched into a single request per step to keep communication overhead low.

<p align="center">
  <img src="media/pictures/my_rgbd.png" width="400" alt="Agent's RGB and depth input in simulation">
  <img src="media/pictures/obstacleSetup.png" width="300" alt="Randomized Unreal Engine training scene"><br>
  <em>The agent's RGB and depth input (left) and a randomized training scene at the start of an episode (right).</em>
</p>

To make the policy transfer to the real world, the simulator randomizes almost everything that the robot shouldn't rely on. That includes floor colours and patterns, light colour, intensity and direction (so shadows can't be used as landmarks), obstacle appearance, and the background objects.

The model is a Soft Actor-Critic with two changes that suit this problem. The first is an **asymmetric** setup. The actor sees only what the real robot would see, which is the camera images and the goal. The two critics instead receive a compact, privileged description of the scene (robot state and obstacle positions) which gives the actor a much cleaner learning signal. The second change is **memory**. Both actor and critics contain a two-layer GRU, so the policy can try to infer how obstacles are moving from the sequence of frames. To train it, the replay buffer samples 32-step sequences and uses the first 10 steps only to warm up the hidden state.

The reward combines dense progress toward the goal, a bonus for arriving, a penalty for collisions, a repulsive penalty near obstacles, and a penalty for long stretches in reverse, since the camera only faces forward. After an initial phase, the arrival, collision and proximity terms start to scale with speed, so the agent learns to slow down near obstacles and arrive in a controlled way.

<p align="center">
  <img src="media/pictures/architettura.png" width="850" alt="Asymmetric recurrent SAC architecture (labels in Italian)">
</p>

<details>
<summary>Network details</summary>

```
ACTOR (on-board sensors only)
RGB    3×224×224 ─► 3 conv (→128 ch) ─► spatial attention ─► 2 conv ─► pool ─► FC ─► 192 ┐
Depth  1×224×224 ─► same structure, 1 input channel ──────────────────────────────►  64 ├─► concat (320) ─► Linear + LayerNorm (256)
Goal   (polar, 2) ─► MLP ─────────────────────────────────────────────────────────►  64 ┘          │
                                                                                                    ▼
                                                    GRU (2 layers, 256) ─► Gaussian head ─► tanh ─► action (v, ω)

CRITIC ×2 (training only, privileged simulator state)
goal (2) + robot state (4) + obstacle positions (40) = 46 ─► MLP (256) ─► GRU (2 layers, 256) ─┐
                                                                        action (v, ω) ──────────┴─► MLP ─► Q(s, a)
                                                          target uses min(Q1, Q2)
```

The spatial attention module takes the channel-wise mean and max of the feature map, passes them through a 7×7 convolution and a sigmoid, and multiplies the resulting mask back onto the features.

</details>

## Results

### Simulation, compared with a classical planner

As a baseline I implemented an Artificial Potential Fields (APF) controller that reads a simulated 2D LiDAR scan taken from one row of the same depth image. Each method ran 16 episodes per scenario, and an episode counted as a success when the robot stopped within 2 m of the goal.

| Scenario            | Success, APF  |   Success, ours   | Collisions, APF | Collisions, ours |
| ------------------- | :-----------: | :---------------: | :-------------: | :--------------: |
| No obstacles        | 100% (16/16)  |   100% (16/16)    |       0%        |        0%        |
| 3 static obstacles  | 87.5% (14/16) |   87.5% (14/16)   |      12.5%      |      12.5%       |
| 9 moving obstacles  | 56.3% (9/16)  | **75.0% (12/16)** |      43.8%      |    **25.0%**     |
| 20 moving obstacles | 25.0% (4/16)  | **56.3% (9/16)**  |      75.0%      |    **43.8%**     |

The two methods are equal in static scenes, but once obstacles move the learned policy pulls clearly ahead. APF reacts only to where obstacles are at that instant and gets trapped when many repulsive fields overlap, while the recurrent policy anticipates motion and makes wide, smooth avoidance manoeuvres. The trade-off is efficiency. In open space APF drives almost straight to the goal, whereas the learned policy takes noticeably wider curves (paths about 1.2× the straight-line distance against 1.05× for APF).

### Real world, Clearpath Warthog UGV and ZED 2i

I ran the simulation-trained policy on campus with a goal 20 m ahead, first in open space and then with a person standing as an obstacle at (10, 0) and at (10, 2). The robot reached the goal in all three runs, going around the person in a smooth arc and then turning back toward the goal.

|                                            No obstacle                                            |                                       Person at (10, 0)                                       |                                       Person at (10, 2)                                       |
| :-----------------------------------------------------------------------------------------------: | :-------------------------------------------------------------------------------------------: | :-------------------------------------------------------------------------------------------: |
| <img src="media/gifs/real_run_1.gif" width="270" alt="Warthog driving to the goal in open space"> |  <img src="media/gifs/real_run_2.gif" width="270" alt="Warthog avoiding a person at (10,0)">  |  <img src="media/gifs/real_run_3.gif" width="270" alt="Warthog avoiding a person at (10,2)">  |
|      <img src="media/pictures/exp1.png" width="270" alt="Recorded trajectory, no obstacle">       | <img src="media/pictures/exp2.png" width="270" alt="Recorded trajectory, obstacle at (10,0)"> | <img src="media/pictures/exp3.png" width="270" alt="Recorded trajectory, obstacle at (10,2)"> |

## Development stages

I reached the final system step by step, and each stage lives in its own folder. The first four use lightweight 2D Gymnasium simulators, which let me validate the algorithm and the recurrent training before moving to Unreal Engine.

| Stage              | What it adds                                                                              |
| ------------------ | ----------------------------------------------------------------------------------------- |
| `goal_only/`       | A 2D unicycle robot that has to reach a random goal, with MLP and GRU versions of SAC.    |
| `static_obstacle/` | A static obstacle between the robot and the goal.                                         |
| `moving_obstacle/` | An obstacle moving along a random elliptical, linear or sinusoidal path.                  |
| `ackerman_noise/`  | Ackermann car dynamics, three moving obstacles and Gaussian noise on the observations.    |
| `unreal/`          | The final system with Unreal Engine, RGB-D input, 8 parallel agents and the APF baseline. |

<details>
<summary>Training setup and curves</summary>

The final model was trained for 800k frames on an NVIDIA RTX PRO 6000.

| Hyperparameter        | Value | Hyperparameter                   | Value           |
| --------------------- | ----- | -------------------------------- | --------------- |
| Parallel agents       | 8     | Replay buffer                    | 50k transitions |
| Batch size            | 1024  | Sequence length and burn-in      | 32 and 10       |
| Frames per collection | 2,000 | Gradient updates per collection  | 250             |
| Initial random frames | 50k   | Learning rate (actor, critic, α) | 6e-5            |
| Discount γ            | 0.99  | Target entropy                   | −2.0            |

<p align="center">
  <img src="media/pictures/evalReward_v52.png" width="600" alt="Mean evaluation reward during training">
</p>

</details>

## Limitations and next steps

Training had not fully converged after 800k frames, and the evaluation reward still oscillates, so the policy is not yet reliable in every configuration. Longer training and a larger replay buffer are the most direct improvements. The single front camera also leaves the robot blind to the sides and rear. Beyond that, I'd like to try Transformer-based memory and additional sensors such as 3D LiDARs.

## Repository contents

The repository contains the Python code for every stage, which covers the simulators, training, inference and the APF baseline (`unreal/baseline_inference.py`). The Unreal Engine project, with its C++ bridge and Blueprints, is not included, so the scripts in `unreal/` need it running in order to work. The training code was developed in the University of Perugia Robotics Laboratory.
