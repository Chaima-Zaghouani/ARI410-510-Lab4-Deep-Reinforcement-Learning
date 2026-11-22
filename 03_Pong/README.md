# Part 3 — Atari Pong: Deep Q-Network (DQN)

## 1. Overview

This experiment applies Deep Q-Learning to the Atari Pong environment, where an agent learns to control a paddle directly from screen pixels.

Unlike CartPole and Lunar Lander, which use numerical state observations, Atari Pong requires image preprocessing and a convolutional neural network (CNN) to estimate action values.

The objective is to train the DQN agent for 1,000,000 environment steps, evaluate its learning progression against a random-agent baseline, and compare gameplay at different stages of training.

## 2. Environment

The experiment uses `PongNoFrameskip-v4` through Gymnasium and the Arcade Learning Environment (ALE).

Pong is a two-player game in which the agent controls one paddle and competes against a built-in opponent.

- **Observation:** Four stacked grayscale frames of size 84 × 84.
- **Action space:** Six discrete Atari actions.
- **Reward:** Positive when the agent wins a point and negative when it loses a point.
- **Game score:** Ranges from −21 to +21.

### Image preprocessing

The following preprocessing techniques are applied:

1. Convert RGB observations to grayscale.
2. Resize each frame to 84 × 84 pixels.
3. Apply frame skipping so the agent selects an action every four game frames.
4. Stack four consecutive processed observations to capture temporal information, including the ball's movement direction.
5. Normalize pixel values from [0, 255] to [0, 1] inside the neural network.

## 3. DQN Implementation

The implementation follows the standard DQN approach, extending the algorithms used in Parts 1 and 2.

### 3.1 Convolutional Neural Network

The Q-network processes four stacked image frames and predicts one Q-value for each available action.

| Layer | Configuration |
|---|---|
| Input | 4 × 84 × 84 |
| Convolution 1 | 32 filters, 8 × 8 kernel, stride 4, ReLU |
| Convolution 2 | 64 filters, 4 × 4 kernel, stride 2, ReLU |
| Convolution 3 | 64 filters, 3 × 3 kernel, stride 1, ReLU |
| Fully connected | 512 neurons, ReLU |
| Output | 6 Q-values |

### 3.2 Experience Replay

A replay buffer stores previously observed transitions containing states, actions, rewards, and terminal indicators.

To reduce memory consumption, image observations are stored using `uint8` arrays.

The next state is reconstructed from the previous stacked frames and the newest frame rather than storing a complete duplicate.

Mini-batches are sampled from the replay buffer to train the Q-network.

### 3.3 Target Network

A separate target network is used to compute temporal-difference targets.

The target network is periodically synchronized with the online Q-network to improve training stability.

### 3.4 Exploration Strategy

The agent follows an epsilon-greedy policy.

Epsilon decreases linearly from 1.0 to 0.01 over the first 150,000 training steps.

A warm-up period of 50,000 steps is used to populate the replay buffer before gradient updates begin.

## 4. Training Configuration

| Hyperparameter | Value |
|---|---|
| Total training steps | 1,000,000 |
| Learning rate | 0.0001 |
| Discount factor (γ) | 0.99 |
| Replay buffer capacity | 100,000 |
| Batch size | 32 |
| Learning starts | 50,000 steps |
| Training frequency | Every 4 steps |
| Target network update | Every 1,000 steps |
| Initial epsilon | 1.0 |
| Final epsilon | 0.01 |
| Epsilon decay | 150,000 steps |
| Checkpoint frequency | Every 100,000 steps |
| Optimizer | Adam |
| Training reward | Clipped to −1, 0, or +1 |

Model checkpoints and experiment outputs were saved to Google Drive to preserve progress during the long training run.

## 5. Experimental Results

### 5.1 Random-Agent Baseline

Before training, a random agent was evaluated in the Pong environment.

The random-agent performance was approximately **−20 points per game**, indicating that randomly selected actions were generally ineffective.

This baseline provides a reference for evaluating the improvement achieved through DQN training.

### 5.2 Training Performance

The DQN agent was trained for 1,000,000 environment steps.

At the beginning of training, the agent performed similarly to the random baseline, with scores close to −21.

As training progressed, the agent gradually learned to return the ball and score points against the opponent.

| Training stage | Observed performance |
|---|---|
| 0–200,000 steps | Performance remained close to the random baseline |
| 200,000–500,000 steps | Initial improvement appeared, although scores remained negative |
| 500,000–800,000 steps | More consistent improvement in the moving-average score |
| 800,000–1,000,000 steps | Continued improvement, with some individual games achieving positive scores |

Near the end of training, the 20-game moving-average score improved to approximately **−4**, compared with approximately −20 for the random agent.

Although the agent had not yet achieved consistently positive average scores, the improvement demonstrates that it learned a substantially more effective policy.

### 5.3 Learning Curve

The following figure shows individual game scores, the 20-game moving average, and the random-agent baseline over the 1,000,000 training steps.

![Atari Pong DQN Learning Curve](figures/learning_curve.png)

The learning curve illustrates the gradual improvement of the DQN agent.

Individual game scores fluctuate throughout training, reflecting variability in the learned policy's performance.

The moving-average curve provides a clearer indication of the overall learning trend, rising from approximately −20 to approximately −4 by the end of training.

## 6. Video Evaluation

To examine how the learned policy changes during training, gameplay videos were recorded using saved checkpoints at 200,000 and 500,000 steps and the final model.

During video evaluation, the agent selects the action with the highest predicted Q-value.

| Checkpoint | Recorded score | Video |
|---|---:|---|
| 200,000 steps | −21 | [Watch video](videos/pong_200000.mp4) |
| 500,000 steps | −18 | [Watch video](videos/pong_500000.mp4) |
| 1,000,000 steps (final) | +6 | [Watch video](videos/pong_final.mp4) |

### 6.1 Early Training — 200,000 Steps

At 200,000 steps, the recorded agent obtained a score of −21.

This result indicates that the policy was still ineffective during this evaluation game, despite having completed a substantial number of training steps.

### 6.2 Intermediate Training — 500,000 Steps

At 500,000 steps, the recorded agent achieved a score of −18.

The improvement relative to the earlier checkpoint suggests that the agent had started learning useful actions, although its performance remained limited.

### 6.3 Final Model — 1,000,000 Steps

The final model achieved a score of **+6** in the recorded evaluation game.

This result demonstrates that the agent was capable of outperforming the built-in opponent in at least one game.

However, the positive video score represents a single evaluation episode and should not be interpreted as the agent's average performance across multiple games.

## 7. Discussion

### Learning Progression

Atari Pong is more challenging than CartPole and Lunar Lander because the agent must extract useful information from visual observations rather than directly receiving numerical state variables.

The initial period of poor performance is consistent with the difficulty of learning useful visual representations and control behavior from experience.

As training continued, the moving-average reward increased, indicating that the agent developed a more effective strategy.

### Performance Fluctuations

Individual game scores varied considerably throughout training.

These fluctuations may result from differences in gameplay trajectories, imperfect action-value estimates, and the remaining exploration during training.

The moving-average curve is therefore more informative than any individual game score when assessing learning progress.

### Comparison with the Random Agent

The trained DQN substantially outperformed the random-agent baseline.

The random agent obtained approximately −20 points per game, while the final training moving average was approximately −4.

Additionally, the final recorded evaluation achieved a positive score of +6.

Together, these results provide evidence that the agent learned useful behavior from pixel-based observations.

### Limitations

Although the final model showed clear improvement, its training moving-average score remained negative.

The recorded video results also represent only one evaluation game per checkpoint.

A more comprehensive evaluation would involve running each checkpoint over multiple episodes and reporting the mean and standard deviation of the resulting scores.

Additional training could potentially improve performance further.

## 8. Repository Structure

```text
03_Pong/
├── Pong_DQN.ipynb
├── README.md
├── figures/
│   └── learning_curve.png
├── results/
│   └── scores.csv
└── videos/
    ├── pong_200000.mp4
    ├── pong_500000.mp4
    └── pong_final.mp4
```

### Files

- **`Pong_DQN.ipynb`** — Google Colab notebook containing the DQN implementation, training, evaluation, and visualization.
- **`figures/learning_curve.png`** — Training performance visualization.
- **`results/scores.csv`** — Individual game scores recorded during training.
- **`videos/`** — Gameplay recordings from intermediate checkpoints and the final model.

## 9. Conclusion

The Atari Pong experiment demonstrates the application of Deep Q-Learning to image-based reinforcement learning.

Using a convolutional Q-network, experience replay, a target network, and epsilon-greedy exploration, the agent learned directly from stacked game frames.

Over 1,000,000 training steps, performance improved substantially relative to the random-agent baseline.

The final recorded game achieved a positive score of +6, while the final moving-average training score remained approximately −4.

These results demonstrate meaningful learning while highlighting the computational demands and variability associated with deep reinforcement learning in visual environments.
