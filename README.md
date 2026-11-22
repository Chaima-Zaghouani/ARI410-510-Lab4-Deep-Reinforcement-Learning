# ARI 410/510 — Lab 4: Deep Reinforcement Learning

**Course:** ARI 410/510  
**Assignment:** Lab 4 — Deep Reinforcement Learning  
**Student:** Chaima Zaghouani  
**Platform:** Google Colab  
**Frameworks:** Python, PyTorch, Gymnasium

## Project Overview

This repository contains the implementation, training, and evaluation of Deep Q-Network (DQN) agents across three reinforcement learning environments:

1. **CartPole-v1** — Balancing a pole using numerical state observations.
2. **LunarLander-v3** — Learning to land a spacecraft safely using discrete control actions.
3. **Atari Pong** — Learning to play Pong directly from image observations using a convolutional neural network.

The experiments explore how Deep Q-Learning performs across environments with increasing complexity, from low-dimensional state spaces to visual observations.

Each experiment includes a Google Colab notebook, training results, learning curves, gameplay recordings, and a discussion of agent performance.

## 1. Experiments

### Part 1 — CartPole-v1

**Objective:** Train a DQN agent to balance a pole on a moving cart and investigate the effect of different random seeds.

**Implementation:**
- Fully connected Q-network
- Experience replay
- Target network
- Epsilon-greedy exploration
- 600 training episodes for each of two random seeds

**Results:**

The agents demonstrated substantial improvement during training, with both seeds achieving high rewards at different stages.

The learning curves also showed temporary performance drops and differences between random seeds, illustrating the variability of DQN training.

**Experiment details:** [CartPole README](01_CartPole/README.md)

### Part 2 — LunarLander-v3

**Objective:** Adapt the CartPole DQN implementation to train an agent to land a spacecraft safely.

**Implementation:**
- Fully connected Q-network
- Eight-dimensional state observations
- Four discrete actions
- Experience replay and target network
- 800 training episodes

**Results:**

| Metric | Result |
|---|---:|
| Training episodes | 800 |
| First episode reaching a 50-game average of 200 | 361 |
| Maximum 50-game moving average | 275.48 |
| Final 50-game average | 265.14 |

The agent learned an effective landing policy and exceeded the 200-point performance benchmark.

**Experiment details:** [Lunar Lander README](02_LunarLander/README.md)

### Part 3 — Atari Pong

**Objective:** Train a convolutional DQN agent to play Atari Pong from visual observations.

**Implementation:**
- Convolutional neural network (CNN)
- Four stacked grayscale frames
- Experience replay
- Target network
- Epsilon-greedy exploration
- 1,000,000 training steps

**Results:**

| Metric | Result |
|---|---:|
| Training steps | 1,000,000 |
| Random-agent baseline | Approximately −20 |
| Final 20-game training average | Approximately −4 |
| Evaluation score at 200,000 steps | −21 |
| Evaluation score at 500,000 steps | −18 |
| Final recorded evaluation score | +6 |

The agent demonstrated substantial improvement over the random baseline. Although its final training average remained negative, the final recorded evaluation achieved a positive score.

**Experiment details:** [Atari Pong README](03_Pong/README.md)

## 2. Comparison of Experiments

| Feature | CartPole-v1 | LunarLander-v3 | Atari Pong |
|---|---|---|---|
| Observation type | Numerical state | Numerical state | Image frames |
| State representation | 4 values | 8 values | 4 × 84 × 84 |
| Action space | 2 actions | 4 actions | 6 actions |
| Network architecture | Fully connected | Fully connected | Convolutional |
| Training duration | 600 episodes × 2 seeds | 800 episodes | 1,000,000 steps |
| Learning outcome | Improved balancing performance | Exceeded 200-point benchmark | Substantially improved over random baseline |

These experiments demonstrate the flexibility of Deep Q-Learning across different observation spaces and control tasks.

CartPole provides a relatively simple environment for investigating learning behavior and random-seed variability.

Lunar Lander introduces more complex control decisions while retaining a low-dimensional numerical state representation.

Atari Pong requires the agent to learn useful visual features and control actions directly from image sequences, increasing the computational demands of training.

## 3. Learning Curves

### CartPole-v1

![CartPole DQN Learning Curves](01_CartPole/figures/learning_curves.png)

### LunarLander-v3

![Lunar Lander DQN Learning Curve](02_LunarLander/figures/learning_curve.png)

### Atari Pong

![Atari Pong DQN Learning Curve](03_Pong/figures/learning_curve.png)

## 4. Repository Structure

```text
ARI410-510-Lab4-Deep-Reinforcement-Learning/
│
├── 01_CartPole/
│   ├── figures/
│   ├── results/
│   ├── videos/
│   ├── CartPole_DQN.ipynb
│   └── README.md
│
├── 02_LunarLander/
│   ├── figures/
│   ├── results/
│   ├── videos/
│   ├── LunarLander_DQN.ipynb
│   └── README.md
│
├── 03_Pong/
│   ├── figures/
│   ├── results/
│   ├── videos/
│   ├── Pong_DQN.ipynb
│   └── README.md
│
├── report/
│
├── .gitignore
└── README.md
```

## 5. Running the Experiments

All experiments were developed and executed using Google Colab.

To reproduce an experiment:

1. Open the corresponding `.ipynb` notebook in Google Colab.
2. Install the required dependencies using the notebook's setup cells.
3. Select an appropriate runtime.
4. Execute the notebook cells in order.
5. Review the generated training results, plots, and gameplay recordings.

A GPU runtime is recommended for Atari Pong due to the computational requirements of convolutional neural network training.

**Note:** Atari Pong training may require several hours. Model checkpoints are saved to Google Drive to preserve training progress.

## 6. Key Findings

The three experiments highlight several important characteristics of Deep Reinforcement Learning.

**Learning improvement:** All three environments demonstrated improvements in agent performance as training progressed.

**Training variability:** Reinforcement learning does not always improve monotonically. Temporary performance drops and differences between training runs can occur.

**Environment complexity:** Moving from numerical observations to image-based observations requires more complex network architectures and substantially greater computational resources.

**Evaluation:** Learning curves and gameplay videos provide complementary evidence of agent behavior. Average performance over multiple episodes is more reliable than a single recorded evaluation.

## 7. Final Report

The final report summarizes the implementation, experimental setup, training results, learning curves, gameplay comparisons, and discussion for all three environments.

**Report:** [Report folder](report/)

## 8. Conclusion

This project demonstrates the application of Deep Q-Learning to three environments with different observation spaces, action spaces, and levels of complexity.

The CartPole experiment illustrated the influence of random seeds and the non-monotonic nature of reinforcement learning.

The Lunar Lander experiment demonstrated successful adaptation of DQN to a more challenging control task, achieving a final 50-episode average reward of 265.14.

The Atari Pong experiment extended DQN to image-based observations using a convolutional neural network. After 1,000,000 training steps, the agent showed substantial improvement over the random-agent baseline and achieved a positive score in the final recorded evaluation.

Together, these experiments illustrate the capabilities and challenges of Deep Q-Learning across increasingly complex reinforcement learning tasks.
