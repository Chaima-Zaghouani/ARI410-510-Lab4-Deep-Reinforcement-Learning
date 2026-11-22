# Part 2 — LunarLander-v3: Deep Q-Network (DQN)

## 1. Overview

This experiment adapts a Deep Q-Network (DQN), originally implemented for CartPole-v1, to train an agent in the more challenging LunarLander-v3 environment using Gymnasium.

The objective is to investigate how DQN learns to control a spacecraft, improve its landing performance through reinforcement learning, and examine the effect of training parameters on learning stability.

The experiment was conducted using Google Colab as part of **ARI 410/510 — Lab 4: Deep Reinforcement Learning**, University of Michigan-Flint, Fall 2026.

## 2. Environment

LunarLander-v3 simulates a spacecraft attempting to land safely between two flags.

- **State space:** 8 continuous observations describing position, velocity, orientation, angular velocity, and ground contact.
- **Action space:** 4 discrete actions: no engine, left orientation engine, main engine, or right orientation engine.
- **Rewards:** Positive rewards for successful landing and progress toward the landing target, with penalties for crashes and fuel consumption.
- **Performance benchmark:** An average reward of 200 is commonly used as the solving threshold.

The agent must learn to control its descent, maintain stability, and land safely.

## 3. DQN Implementation

The DQN algorithm was adapted from the CartPole implementation provided in the course starter notebook.

The implementation retains the same core reinforcement learning components:

- Epsilon-greedy exploration.
- Experience replay buffer.
- Online Q-network and target Q-network.
- Bellman Q-learning targets.
- Mini-batch gradient descent using the Adam optimizer.

The neural network automatically adjusts its input and output dimensions to match the LunarLander-v3 environment.

### Training Configuration

| Parameter | CartPole-v1 | LunarLander-v3 |
|---|---:|---:|
| Training episodes | 600 | 800 |
| Random seed | 0 | 0 |
| Learning rate | 0.001 | 0.0005 |
| Discount factor (γ) | 0.99 | 0.99 |
| Replay buffer capacity | 10,000 | 50,000 |
| Batch size | 32 | 64 |
| Target network update interval | 500 steps | 1,000 steps |
| Initial epsilon | 1.0 | 1.0 |
| Minimum epsilon | 0.1 | 0.05 |
| Epsilon decay per episode | 0.99 | 0.995 |

The Lunar Lander configuration uses a larger replay buffer, smaller learning rate, slower exploration decay, and longer training duration to accommodate the increased difficulty of the environment.

## 4. Experimental Results

### Training Performance

The DQN agent demonstrated substantial improvement over 800 training episodes.

| Episode | Average reward (last 50) | Epsilon |
|---|---:|---:|
| 0 | -190.0 | 0.995 |
| 100 | -101.6 | 0.603 |
| 200 | -32.2 | 0.365 |
| 300 | 102.7 | 0.221 |
| 400 | 230.8 | 0.134 |
| 500 | 244.6 | 0.081 |
| 600 | 252.3 | 0.050 |
| 700 | 273.2 | 0.050 |

*At episode 0, the reported value represents the first episode's reward. Subsequent values are averages over the latest 50 episodes.*

The 50-episode moving-average reward increased steadily during the early stages of training and first reached the **200-point benchmark at episode 361**. The highest recorded moving-average reward was **275.48**, while the final average over the last 50 training episodes was **265.14**.

These results demonstrate that the agent learned an effective control policy and maintained strong performance toward the end of training. Although temporary reward fluctuations occurred, the overall learning trend was positive and the final average exceeded the 200-point benchmark.

### Learning Curve

![LunarLander-v3 DQN Learning Curve](figures/learning_curve.png)

The figure presents the 50-episode moving-average reward throughout training, with reference lines at 0 and 200.

The learning process can be divided into three stages:

1. **Early training (episodes 1–230):** Rewards were initially negative but gradually increased as the agent explored the environment.
2. **Rapid improvement (approximately episodes 230–370):** The agent's average reward increased sharply, crossing zero and subsequently exceeding 200.
3. **Later training (approximately episodes 370–800):** The agent generally maintained high rewards, with temporary fluctuations and recoveries.

The final learning curve indicates that the DQN acquired an effective control policy under the selected training configuration.

## 5. Agent Behavior

Videos were recorded at different stages of training to observe changes in the agent's behavior.

| Training stage | Video |
|---|---|
| Episode 0 | [Initial agent](videos/lunarlander_seed0_episode_0.mp4) |
| Episode 200 | [Early training](videos/lunarlander_seed0_episode_200.mp4) |
| Episode 400 | [Intermediate training](videos/lunarlander_seed0_episode_400.mp4) |
| Episode 600 | [Later training](videos/lunarlander_seed0_episode_600.mp4) |
| Final agent | [Final evaluation](videos/lunarlander_seed0_final.mp4) |

### Final Agent Evaluation

In the final recorded evaluation episode, the trained agent demonstrated a successful landing.

The lander descended toward the landing area while maintaining a relatively stable orientation. During its approach, it used engine actions to adjust its movement and position itself between the two flags.

The lander reached the landing platform and remained upright without an apparent crash.

This behavior is consistent with the strong training rewards and suggests that the DQN learned a useful landing policy.

However, the final video represents a single evaluation episode. Additional independent evaluation episodes would be necessary to quantify the agent's landing success rate.

## 6. Discussion

### Adaptation from CartPole

Lunar Lander presents a more complex control problem than CartPole because it requires coordinated horizontal and vertical movement, orientation control, and appropriate engine activation.

To address this increased difficulty, several training parameters were adjusted.

The replay buffer was increased from 10,000 to 50,000 transitions to retain a larger collection of experiences. The learning rate was reduced from 0.001 to 0.0005, while the target network update interval was increased to 1,000 steps.

Exploration was also reduced more gradually by changing the epsilon decay factor from 0.99 to 0.995, allowing the agent to explore for longer.

The number of training episodes was increased from 600 to 800.

### Learning Stability

Although the overall learning curve improved substantially, temporary reward decreases occurred during training, including around episodes 430–480.

Such fluctuations may arise from changes in replay-buffer experiences, Q-value estimation errors, and updates to the target network.

The agent subsequently recovered and maintained average rewards above 200 during the later stages of training.

### Experimental Limitations

The experiment used one random seed and one main training configuration.

Although the results were strong, they do not establish that the same performance would be achieved across different seeds or parameter settings.

Further experiments could investigate the reproducibility of the results and evaluate the trained agent across multiple independent episodes.

## 7. Repository Contents

```text
02_LunarLander/
├── LunarLander_DQN.ipynb
├── figures/
│   └── learning_curve.png
├── results/
│   └── rewards.csv
├── videos/
│   ├── lunarlander_seed0_episode_0.mp4
│   ├── lunarlander_seed0_episode_200.mp4
│   ├── lunarlander_seed0_episode_400.mp4
│   ├── lunarlander_seed0_episode_600.mp4
│   └── lunarlander_seed0_final.mp4
└── README.md
```

The notebook contains the DQN implementation and training procedure. The figures and results folders contain the learning curve and episode reward data, while the videos folder contains recordings of the agent at different training stages.

## 8. Tools and Libraries

- Python
- Google Colab
- PyTorch
- Gymnasium
- NumPy
- Matplotlib
- Pandas
- ImageIO

## 9. Conclusion

The LunarLander-v3 experiment demonstrated that the DQN implementation originally developed for CartPole could be successfully adapted to a more challenging control environment.

The agent's average reward improved substantially during training, reaching **265.14 over the final 50 episodes**, above the 200-point benchmark.

The final recorded evaluation episode also showed a successful landing between the two flags.

These results demonstrate the effectiveness of the selected DQN configuration for this experiment while highlighting the importance of training duration, exploration, and careful evaluation of reinforcement learning performance.
