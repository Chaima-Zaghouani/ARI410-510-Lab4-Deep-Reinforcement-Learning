# Part 1 — CartPole-v1: Deep Q-Network (DQN)

## 1. Overview

This experiment implements a Deep Q-Network (DQN) to train an agent to balance a pole on a moving cart in the CartPole-v1 environment using Gymnasium.

The objective is to investigate how a DQN agent learns through interaction with its environment, evaluate its performance across different random seeds, and observe the stability of the learning process.

The experiment was conducted in Google Colab as part of **ARI 410/510 — Lab 4: Deep Reinforcement Learning**, University of Michigan-Flint, Fall 2026.

## 2. Environment

The CartPole-v1 environment consists of a cart that moves horizontally while balancing an attached pole.

- **State space:** 4 continuous observations representing cart position, cart velocity, pole angle, and pole angular velocity.
- **Action space:** 2 discrete actions (move left or move right).
- **Reward:** +1 for each time step the pole remains balanced.
- **Maximum episode reward:** 500.

The agent aims to maximize its cumulative reward by keeping the pole balanced for as long as possible.

## 3. DQN Implementation

The DQN algorithm approximates action values using a neural network and learns through interaction with the environment.

The implementation includes:

- Epsilon-greedy exploration.
- Experience replay buffer.
- Target neural network.
- Q-learning updates.
- Mini-batch optimization.

### Training Configuration

| Parameter | Value |
|---|---|
| Training episodes | 600 |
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

| Episode | Seed 0 | Seed 1 |
|---|---:|---:|
| 0 | 18.0 | 29.0 |
| 100 | 85.7 | 24.9 |
| 200 | 119.7 | 170.5 |
| 300 | 153.8 | 163.1 |
| 400 | 185.9 | 235.1 |
| 500 | 262.0 | 335.5 |

*Values represent the average reward over the last 50 episodes, as reported during training.*

### Learning Curves

![CartPole DQN Learning Curves](figures/learning_curves.png)

The figure compares the 20-episode moving average rewards obtained from two independent training runs.

Both agents initially achieved relatively low rewards before improving as training progressed.

Seed 0 reached a moving average close to 480 around episode 460, followed by a sharp performance decline and subsequent recovery.

Seed 1 reached a moving average around 450 near episode 420 but experienced a substantial decrease toward the end of training.

These results demonstrate that DQN can learn effective control policies while exhibiting instability during training.

## 5. Discussion

### Effect of Random Seeds

The two training runs followed different learning trajectories despite using identical hyperparameters.

Seed 1 achieved higher average rewards at several intermediate training stages, while Seed 0 maintained better performance near the end.

This variation highlights the importance of evaluating reinforcement learning algorithms across multiple random seeds rather than relying on a single training run.

### Training Instability

Both learning curves exhibited temporary performance decreases after periods of improvement.

Potential explanations include changes in the distribution of experiences stored in the replay buffer, fluctuations in neural-network Q-value estimates, and periodic updates to the target network.

These observations illustrate that DQN learning is not necessarily monotonic and that improved performance at one training stage does not guarantee continued improvement.

## 6. Repository Contents

```text
01_CartPole/
├── CartPole_DQN.ipynb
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
└── README.md
```

The notebook contains the DQN implementation, training procedures, and learning curve generation.

The `figures` folder contains the comparison plot, `results` contains the episode reward data, and `videos` contains recordings of agent behavior at different training stages.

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

Both training runs achieved substantial improvements compared with their initial performance. However, the differences between random seeds and the observed reward fluctuations emphasize the importance of repeated experiments and careful evaluation of reinforcement learning algorithms.


