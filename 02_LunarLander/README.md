# Part 2 — LunarLander-v3: Deep Q-Network (DQN)

## 1. Overview

This experiment adapts a Deep Q-Network (DQN), originally implemented for CartPole-v1, to train an agent in the more challenging LunarLander-v3 environment using Gymnasium.

The objective is to investigate how DQN learns to control a spacecraft, improve its landing performance through reinforcement learning, and examine the learning behavior under an adapted training configuration.

The experiment was conducted using Google Colab as part of **ARI 410/510 — Lab 4: Deep Reinforcement Learning**, University of Michigan-Flint, Fall 2026.

## 2. Environment

LunarLander-v3 simulates a spacecraft attempting to land safely between two flags.

- **State space:** 8 numerical observations, consisting of six continuous values representing horizontal and vertical position, horizontal and vertical velocity, orientation, and angular velocity, together with two binary indicators representing ground contact for each landing leg.
- **Action space:** 4 discrete actions: no engine activation, left orientation engine, main engine, or right orientation engine.
- **Rewards:** Positive rewards for successful landing and progress toward the landing target, with penalties for crashes and fuel consumption.
- **Performance benchmark:** An average reward of 200 is commonly used as a benchmark for solving the environment.

The agent must learn to control its descent, maintain stability, and land safely while minimizing unnecessary engine activation.

## 3. DQN Implementation

The DQN algorithm was adapted from the CartPole implementation provided in the course starter notebook.

The implementation retains the same core reinforcement learning components:

- Fully connected Q-network.
- Epsilon-greedy exploration.
- Experience replay buffer.
- Online Q-network and target Q-network.
- Bellman Q-learning targets.
- Mini-batch optimization using the Adam optimizer.

The neural network automatically adjusts its input and output dimensions to match the LunarLander-v3 environment, using eight input observations and four output Q-values corresponding to the available actions.

### Training Configuration

| Parameter | CartPole-v1 | LunarLander-v3 |
|---|---:|---:|
| Training episodes per run | 600 | 800 |
| Random seeds | 0, 1 | 0 |
| Learning rate | 0.001 | 0.0005 |
| Discount factor (γ) | 0.99 | 0.99 |
| Replay buffer capacity | 10,000 | 50,000 |
| Batch size | 32 | 64 |
| Target network update interval | 500 steps | 1,000 steps |
| Initial epsilon | 1.0 | 1.0 |
| Minimum epsilon | 0.1 | 0.05 |
| Epsilon decay per episode | 0.99 | 0.995 |

The Lunar Lander configuration uses a larger replay buffer, larger batch size, smaller learning rate, slower exploration decay, and longer training duration to accommodate the increased difficulty of the environment.

The core DQN algorithm remains unchanged, while the environment-specific dimensions and training hyperparameters are adapted.

## 4. Experimental Results

### Training Performance

The DQN agent demonstrated substantial improvement over 800 training episodes.

| Episode index (zero-based) | Average reward (last 50) | Epsilon |
|---|---:|---:|
| 0 | -190.0 | 0.995 |
| 100 | -101.6 | 0.603 |
| 200 | -32.2 | 0.365 |
| 300 | 102.7 | 0.221 |
| 400 | 230.8 | 0.134 |
| 500 | 244.6 | 0.081 |
| 600 | 252.3 | 0.050 |
| 700 | 273.2 | 0.050 |

*Values represent the average reward over the most recent 50 episodes (or fewer at the beginning of training), as reported during training. Episode indices in this table are zero-based. Epsilon values are reported after the corresponding episode's exploration decay.*

### Performance Summary

| Metric | Result |
|---|---:|
| Total training episodes | 800 |
| First episode reaching a 50-episode moving average of 200 | 361 |
| Maximum 50-episode moving average | 275.48 |
| Final 50-episode moving average | 265.14 |

The 50-episode moving-average reward increased substantially during the early stages of training and first reached the **200-point benchmark at episode 361**.

The highest recorded moving-average reward was **275.48**, while the final average over the last 50 training episodes was **265.14**.

These results demonstrate that the agent learned an effective control policy and maintained strong performance toward the end of training. Although temporary reward fluctuations occurred, the overall learning trend was positive and the final average exceeded the 200-point benchmark.

### Learning Curve

![LunarLander-v3 DQN Learning Curve](figures/learning_curve.png)

The figure presents the 50-episode moving-average reward throughout training, with reference lines at 0 and 200.

The curve begins at episode 50 because a complete moving-average window requires 50 training episodes.

The learning process can be divided into three stages:

1. **Early training (approximately episodes 1–230):** Rewards were initially negative but gradually increased as the agent explored the environment and collected training experiences.

2. **Rapid improvement (approximately episodes 230–370):** The agent's average reward increased sharply, crossing zero and subsequently exceeding the 200-point benchmark.

3. **Later training (approximately episodes 370–800):** The agent generally maintained high rewards, with temporary fluctuations and subsequent recoveries.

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

### Gameplay Evaluation

The gameplay recordings complement the learning curve by providing a qualitative way to examine changes in the agent's descent, orientation control, horizontal movement, and landing behavior throughout training.

The intermediate recordings provide additional opportunities to observe the agent's behavior before and after the substantial improvement shown in the learning curve.

Individual gameplay evaluations may differ from the moving-average training rewards because each recording represents a single evaluation episode rather than an average across multiple training episodes.

### Final Agent Evaluation

In the final recorded evaluation episode, the trained agent demonstrated an apparently successful landing.

The lander descended toward the landing area while maintaining a relatively stable orientation. During its approach, it used engine actions to adjust its movement and position itself between the two flags.

The lander reached the landing platform and remained upright without an apparent crash.

This behavior is consistent with the strong training rewards and suggests that the DQN learned a useful landing policy.

However, the final video represents a single evaluation episode. Additional independent evaluation episodes would be necessary to quantify the agent's landing success rate and determine the consistency of its performance.

## 6. Discussion

### Adaptation from CartPole

Lunar Lander presents a more complex control problem than CartPole because it requires coordinated horizontal and vertical movement, orientation control, and appropriate engine activation.

Unlike CartPole, where the agent selects between two actions using four state observations, Lunar Lander requires the agent to select among four actions using eight state observations.

To address this increased difficulty, several training parameters were adjusted:

- **Replay buffer capacity:** Increased from 10,000 to 50,000 transitions to retain a larger and potentially more diverse collection of experiences.

- **Learning rate:** Reduced from 0.001 to 0.0005 to encourage smaller parameter updates and potentially improve learning stability.

- **Batch size:** Increased from 32 to 64 to incorporate more experiences into each optimization step and potentially reduce variability in gradient estimates.

- **Target network update interval:** Increased from 500 to 1,000 steps to keep the Q-learning targets fixed for longer periods between updates.

- **Epsilon decay:** Changed from 0.99 to 0.995 to reduce exploration more gradually and allow the agent to explore the more complex environment for longer.

- **Minimum epsilon:** Reduced from 0.1 to 0.05 to allow the agent to rely more heavily on its learned policy during later training while retaining some exploration.

- **Training duration:** Increased from 600 to 800 episodes to provide additional opportunities to learn the more complex control task.

The discount factor remained unchanged at 0.99, allowing the agent to consider future rewards when learning its policy.

These modifications were intended to accommodate the increased complexity of Lunar Lander. However, because the parameters were adjusted together, their individual contributions to the observed improvement were not independently measured.

### Learning Stability

Although the overall learning curve improved substantially, temporary reward decreases occurred during training.

For example, between approximately episodes 430 and 480, the 50-episode moving-average reward decreased from around 240 to approximately 200 before recovering.

Such fluctuations may arise from changes in the distribution of experiences stored in the replay buffer, Q-value estimation errors, and periodic updates to the target network.

These are potential explanations rather than experimentally confirmed causes of the observed performance fluctuations.

The agent subsequently recovered and maintained average rewards above 200 during the later stages of training.

Compared with the CartPole experiments, the Lunar Lander run exhibited relatively stable performance toward the end of training. However, this comparison is based on the observed runs and does not establish that Lunar Lander is inherently more stable than CartPole.

### Experimental Limitations

The experiment used one random seed and one main training configuration.

Although the results were strong, they do not establish that the same performance would be achieved across different random seeds or parameter settings.

Furthermore, multiple hyperparameters were modified simultaneously. Therefore, the individual effect of each modification cannot be determined from this experiment alone.

The reported moving-average rewards were collected during training and should not be interpreted as independent evaluation averages.

Similarly, the final gameplay video represents only one evaluation episode and does not establish an overall landing success rate.

Further experiments could investigate the reproducibility of the results, compare alternative hyperparameter configurations, and evaluate the trained agent across multiple independent episodes.

## 7. Repository Contents

```text
02_LunarLander/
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
├── LunarLander_DQN.ipynb
└── README.md
```

The notebook contains the DQN implementation, training procedure, and learning curve generation.

The `figures` folder contains the learning curve, `results` contains the episode reward data, and `videos` contains recordings of agent behavior at different training stages.

### Experiment Files

- [Google Colab Notebook](LunarLander_DQN.ipynb)
- [Training Rewards](results/rewards.csv)
- [Learning Curve](figures/learning_curve.png)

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

The maximum 50-episode moving-average reward reached **275.48**, demonstrating strong performance under the selected training configuration.

The final recorded evaluation episode also showed an apparently successful landing between the two flags.

Although temporary performance fluctuations occurred, the agent recovered and maintained strong average rewards toward the end of training.

These results demonstrate the effectiveness of the selected DQN configuration for this experiment while highlighting the importance of appropriate training parameters, exploration, training duration, and careful evaluation of reinforcement learning performance.

Additional experiments across different random seeds and independent evaluation episodes would provide a more comprehensive assessment of the agent's performance and reproducibility.
