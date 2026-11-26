# Part 1 — CartPole-v1: Deep Q-Network (DQN)

## 1. Overview

This experiment implements a Deep Q-Network (DQN) to train an agent to balance a pole on a moving cart in the CartPole-v1 environment using Gymnasium.

The objective is to investigate how a DQN agent learns through interaction with its environment, evaluate its performance across different random seeds, and observe the stability of the learning process.

The experiment was conducted in Google Colab as part of **ARI 410/510 — Lab 4: Deep Reinforcement Learning**, University of Michigan-Flint, Fall 2026.

## 2. Environment

The CartPole-v1 environment consists of a cart that moves horizontally while balancing an attached pole.

- **State space:** 4 continuous observations representing cart position, cart velocity, pole angle, and pole angular velocity.
- **Action space:** 2 discrete actions (move left or move right).
- **Reward:** +1 for each environment step, including the terminal step.
- **Maximum episode reward:** 500.

The agent aims to maximize its cumulative reward by keeping the pole balanced for as long as possible.

## 3. DQN Implementation

The DQN algorithm approximates action values using a neural network and learns through interaction with the environment.

The implementation includes:

- Fully connected Q-network.
- Epsilon-greedy exploration.
- Experience replay buffer.
- Target neural network.
- Q-learning updates.
- Mini-batch optimization.

### Training Configuration

| Parameter | Value |
|---|---|
| Training episodes per seed | 600 |
| Random seeds | 0, 1 |
| Learning rate | 0.001 |
| Discount factor (γ) | 0.99 |
| Replay buffer capacity | 10,000 |
| Batch size | 32 |
| Target network update interval | 500 steps |
| Initial epsilon | 1.0 |
| Minimum epsilon | 0.1 |
| Epsilon decay | 0.99 |

Both runs used the same training configuration, with only the random seed changed.

## 4. Experimental Results

### Training Performance

The DQN agent demonstrated substantial learning improvement across both random seeds, although the training curves exhibited considerable fluctuations.

| Episode index (zero-based) | Seed 0 | Seed 1 |
|---|---:|---:|
| 0 | 18.0 | 29.0 |
| 100 | 85.7 | 24.9 |
| 200 | 119.7 | 170.5 |
| 300 | 153.8 | 163.1 |
| 400 | 185.9 | 235.1 |
| 500 | 262.0 | 335.5 |

*Values represent the average reward over the most recent 50 episodes (or fewer at the beginning of training), as reported during training. Episode indices in this table are zero-based.*

### Learning Curves

![CartPole DQN Learning Curves](figures/learning_curves.png)

The figure compares the 20-episode moving average rewards obtained from two independent training runs.

Both agents initially achieved relatively low rewards before improving as training progressed.

Seed 0 reached a 20-episode moving average close to 480 around episode 460, followed by a sharp decline to approximately 95 around episode 490 and subsequent recovery. The run finished with a moving average of approximately 270.

Seed 1 reached a 20-episode moving average above 450 around episode 410 but experienced a substantial decrease toward the end of training, finishing at approximately 80.

These results demonstrate that DQN can learn effective control policies while exhibiting instability during training.

Note that the training performance table uses a 50-episode moving average, whereas the learning curves use a 20-episode moving average. Therefore, the values reported in the table may differ from those displayed in the figure.

## 5. Discussion

### Effect of Random Seeds

The two training runs followed different learning trajectories despite using identical hyperparameters.

Seed 1 achieved higher average rewards at several intermediate training stages, while Seed 0 maintained better performance near the end.

Different random seeds can influence network initialization, exploration decisions, and the experiences collected during training. These differences can affect the learning process and lead to different performance outcomes.

This variation highlights the importance of evaluating reinforcement learning algorithms across multiple random seeds rather than relying on a single training run.

### Training Instability

Both learning curves exhibited performance decreases after periods of improvement.

For example, Seed 0 experienced a sharp decline in its 20-episode moving average from approximately 480 to 95 between episodes 460 and 490 before recovering.

One possible explanation is that the distribution of experiences stored in the replay buffer changes as the agent interacts with the environment. As older experiences are replaced by newer ones, the training data may become less representative of previously successful behavior.

Another possible explanation is that periodic updates to the target network change the Q-learning targets used during optimization. Combined with fluctuations in neural-network Q-value estimates, these updates may temporarily reduce the effectiveness of the learned policy.

These are potential explanations rather than experimentally confirmed causes of the observed performance decline.

These observations illustrate that DQN learning is not necessarily monotonic and that improved performance at one training stage does not guarantee continued improvement.

### Gameplay Evaluation

The gameplay recordings complement the learning curves by illustrating the agent's behavior at different stages of training.

For both random seeds, gameplay videos were recorded at:

- The beginning of training (episode index 0).
- Episode index 200.
- Episode index 400.
- The end of training.

The recordings provide a qualitative way to examine how the agent's ability to balance the pole changes throughout training.

Individual gameplay evaluations may differ from the moving-average training rewards because each recording represents a single evaluation episode rather than an average across multiple training episodes.

The learning curves and gameplay recordings together demonstrate that successful performance at an intermediate training stage does not necessarily guarantee stable performance at the end of training.

## 6. Repository Contents

```text
01_CartPole/
├── figures/
│   └── learning_curves.png
├── results/
│   └── rewards.csv
├── videos/
│   ├── cartpole_episode_0.mp4
│   ├── cartpole_episode_200.mp4
│   ├── cartpole_episode_400.mp4
│   ├── cartpole_final.mp4
│   ├── cartpole_seed1_episode_0.mp4
│   ├── cartpole_seed1_episode_200.mp4
│   ├── cartpole_seed1_episode_400.mp4
│   └── cartpole_seed1_final.mp4
├── CartPole_DQN.ipynb
└── README.md
```

The notebook contains the DQN implementation, training procedures, and learning curve generation.

The `figures` folder contains the comparison plot, `results` contains the episode reward data, and `videos` contains recordings of agent behavior at different training stages.

### Experiment Files

- [Google Colab Notebook](CartPole_DQN.ipynb)
- [Training Rewards](results/rewards.csv)
- [Learning Curves](figures/learning_curves.png)

### Gameplay Videos

| Training Stage | Seed 0 | Seed 1 |
|---|---|---|
| Episode 0 | [Video](videos/cartpole_episode_0.mp4) | [Video](videos/cartpole_seed1_episode_0.mp4) |
| Episode 200 | [Video](videos/cartpole_episode_200.mp4) | [Video](videos/cartpole_seed1_episode_200.mp4) |
| Episode 400 | [Video](videos/cartpole_episode_400.mp4) | [Video](videos/cartpole_seed1_episode_400.mp4) |
| Final Agent | [Video](videos/cartpole_final.mp4) | [Video](videos/cartpole_seed1_final.mp4) |

## 7. Tools and Libraries

- Python
- Google Colab
- PyTorch
- Gymnasium
- NumPy
- Matplotlib
- ImageIO

## 8. Conclusion

The CartPole experiment demonstrated that DQN can learn to balance a pole using only four state observations.

Both training runs achieved substantial improvements compared with their initial performance. However, the differences between random seeds and the observed reward fluctuations demonstrate that learning progress is not always stable.

Although both agents achieved high rewards during training, Seed 0 maintained better performance near the end, while Seed 1 experienced a substantial performance decline.

These findings emphasize the importance of repeated experiments, monitoring learning curves throughout training, and using both quantitative results and gameplay recordings to evaluate reinforcement learning algorithms.
