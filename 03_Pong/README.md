# Part 3 — Atari Pong: Deep Q-Network (DQN)

## 1. Overview

This experiment applies Deep Q-Learning to the Atari Pong environment, where an agent learns to control a paddle directly from screen pixels.

Unlike CartPole and Lunar Lander, which use numerical state observations, Atari Pong requires image preprocessing and a convolutional neural network (CNN) to estimate action values.

The objective is to train the DQN agent for 1,000,000 agent-environment interaction steps, evaluate its learning progression against a random-agent baseline, and compare gameplay at different stages of training.

The experiment was conducted using Google Colab as part of **ARI 410/510 — Lab 4: Deep Reinforcement Learning**, University of Michigan-Flint, Fall 2026.

## 2. Environment

The experiment uses `PongNoFrameskip-v4` through Gymnasium and the Arcade Learning Environment (ALE).

Pong is a two-player game in which the agent controls one paddle and competes against a built-in opponent.

- **Observation space:** Four stacked grayscale frames of size 84 × 84, resulting in an input representation of 4 × 84 × 84.
- **Action space:** Six discrete Atari actions.
- **Reward:** +1 when the agent wins a point, −1 when it loses a point, and 0 otherwise.
- **Game score:** Ranges from −21 to +21 for a complete game.
- **Objective:** Maximize the cumulative game score by returning the ball and scoring points against the opponent.

### Image Preprocessing

The following preprocessing techniques are applied:

1. Perform random no-op actions during environment initialization to introduce variability in the starting conditions.
2. Apply frame skipping with an action repetition of four emulator frames, unless the episode ends earlier.
3. Apply max-pooling over recent frames to reduce visual flickering.
4. Convert RGB observations to grayscale.
5. Resize each processed frame to 84 × 84 pixels.
6. Stack four consecutive processed observations to capture temporal information, including the ball's movement direction.
7. Normalize pixel values from [0, 255] to [0, 1] inside the neural network.

These preprocessing operations reduce the dimensionality of the visual observations while preserving information relevant to gameplay.

## 3. DQN Implementation

The implementation follows the standard DQN approach, extending the algorithms used in Parts 1 and 2 to image-based observations.

The main components include:

- Convolutional Q-network.
- Epsilon-greedy exploration.
- Memory-efficient experience replay buffer.
- Online Q-network and target Q-network.
- Bellman Q-learning targets.
- Mini-batch optimization using the Adam optimizer.
- Huber loss for temporal-difference error optimization.

### 3.1 Convolutional Neural Network

The Q-network processes four stacked image frames and predicts one Q-value for each available action.

| Layer | Configuration | Output dimensions |
|---|---|---|
| Input | Four stacked grayscale frames | 4 × 84 × 84 |
| Convolution 1 | 32 filters, 8 × 8 kernel, stride 4, ReLU | 32 × 20 × 20 |
| Convolution 2 | 64 filters, 4 × 4 kernel, stride 2, ReLU | 64 × 9 × 9 |
| Convolution 3 | 64 filters, 3 × 3 kernel, stride 1, ReLU | 64 × 7 × 7 |
| Flatten | Flatten convolutional features | 3,136 |
| Fully connected | 512 neurons, ReLU | 512 |
| Output | One Q-value per action | 6 |

The convolutional layers extract spatial features from the game frames, while the fully connected layers estimate the expected cumulative reward associated with each available action.

Unlike the fully connected networks used in CartPole and Lunar Lander, this architecture allows the agent to learn relevant visual features directly from pixel-based observations.

### 3.2 Experience Replay

A replay buffer stores previously observed transitions containing states, actions, rewards, and terminal indicators.

To reduce memory consumption, image observations are stored using `uint8` arrays rather than floating-point arrays.

The next state is reconstructed from the previous stacked frames and the newest frame rather than storing a complete duplicate of the stacked observation.

Mini-batches are randomly sampled from the replay buffer to train the Q-network.

Experience replay reduces temporal correlations between consecutive training samples and allows previously collected experiences to be reused during optimization.

### 3.3 Target Network

A separate target network is used to compute temporal-difference targets.

The target network is periodically synchronized with the online Q-network to provide more stable learning targets.

The online network is optimized using Huber loss, implemented through PyTorch's `smooth_l1_loss` function.

Huber loss is less sensitive to large prediction errors than mean squared error, which can help improve optimization stability.

### 3.4 Exploration Strategy

The agent follows an epsilon-greedy policy during training.

Epsilon decreases linearly from 1.0 to 0.01 over the first 150,000 training steps.

A replay-buffer warm-up period of 50,000 steps is used to collect experiences before gradient updates begin.

Epsilon-greedy action selection is applied during this warm-up period, with epsilon decreasing according to the exploration schedule.

After the exploration decay period, epsilon remains at 0.01, allowing the agent to primarily exploit its learned policy while retaining a small probability of random exploration.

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
| Exploration schedule | Linear decay |
| Frame skip | 4 |
| Frame stack | 4 |
| Checkpoint frequency | Every 100,000 steps |
| Optimizer | Adam |
| Loss function | Huber loss |
| Training reward | Clipped to −1, 0, or +1 |

The training step count refers to agent-environment interactions rather than individual emulator frames. With a frame skip of four, each agent action is normally repeated over four emulator frames.

Model checkpoints and experiment outputs were saved to Google Drive to preserve progress during the long training run.

A GPU runtime was used to accommodate the computational requirements of convolutional neural network training.

## 5. Experimental Results

### 5.1 Random-Agent Baseline

Before training, a random agent was evaluated over three games in the Pong environment.

| Evaluation game | Score |
|---|---:|
| Game 1 | −20 |
| Game 2 | −21 |
| Game 3 | −20 |
| **Mean score** | **−20.33** |

The random-agent performance was approximately −20 points per game, indicating that randomly selected actions were generally ineffective.

This baseline provides a reference for evaluating the improvement achieved through DQN training.

However, because the baseline was calculated using only three games, it represents a limited estimate of random-agent performance.

### 5.2 Training Performance

The DQN agent was trained for 1,000,000 agent-environment interaction steps.

At the beginning of training, the agent performed similarly to the random baseline, with scores close to −21.

As training progressed, the agent gradually learned to return the ball and score points against the opponent.

| Training stage | Observed performance |
|---|---|
| 0–200,000 steps | Performance remained close to the random-agent baseline. |
| 200,000–500,000 steps | Initial improvement appeared, although the moving-average score remained negative. |
| 500,000–800,000 steps | More consistent improvement in the moving-average score was observed. |
| 800,000–1,000,000 steps | Continued improvement occurred, with some individual games achieving positive scores. |

### 5.3 Performance Summary

| Metric | Result |
|---|---:|
| Total training steps | 1,000,000 |
| Recorded training games | 488 |
| Random-agent mean score | −20.33 |
| First 20-game moving average | −20.60 |
| Final 20-game moving average | −3.65 |
| Best 20-game moving average | −3.65 |
| Highest individual training score | +17 |
| Lowest individual training score | −21 |
| Number of positive training games | 8 |
| Last recorded training game score | +11 |
| Improvement over random-agent baseline | +16.68 points |

Near the end of training, the 20-game moving-average score improved to **−3.65**, compared with **−20.33** for the random-agent baseline.

The final training moving average was approximately 16.68 points higher than the random-agent mean score.

Although the agent had not yet achieved consistently positive average scores, the improvement demonstrates that it learned a substantially more effective policy under the selected training configuration.

The last completed training game was recorded at step 997,071. The training process continued until the configured limit of 1,000,000 steps, but game scores were recorded only when games ended.

### 5.4 Learning Curve

![Atari Pong DQN Learning Curve](figures/learning_curve.png)

The figure shows individual game scores, the 20-game moving average, and the random-agent baseline throughout training.

- **Light blue line:** Individual training game scores.
- **Orange line:** Moving average over the most recent 20 completed games.
- **Gray dashed line:** Random-agent mean score of −20.33.

The learning curve illustrates the gradual improvement of the DQN agent.

During the early stages, most game scores remained close to the random-agent baseline. As training progressed, individual scores became more variable, and the moving-average score gradually increased.

An isolated positive score of +10 occurred at approximately 245,000 training steps. However, subsequent games remained mostly negative, indicating that this individual result did not represent consistently strong performance at that stage.

The highest individual training score of +17 was recorded near the end of training.

The moving-average curve provides a clearer indication of the overall learning trend, increasing from −20.60 over the first 20 completed games to −3.65 over the final 20 completed games.

These results demonstrate meaningful learning while also showing that the agent's performance remained variable.

## 6. Video Evaluation

To examine how the learned policy changes during training, gameplay videos were recorded using saved checkpoints at 200,000 and 500,000 steps and the final model.

The evaluations were conducted using a separate evaluation environment with the same reset seed of 7.

During evaluation, the agent follows a greedy policy, selecting the action with the highest predicted Q-value without epsilon-greedy exploration.

| Checkpoint | Recorded score | Outcome | Video |
|---|---:|---|---|
| 200,000 steps | −21 | Loss | [Watch video](videos/pong_200000.mp4) |
| 500,000 steps | −18 | Loss | [Watch video](videos/pong_500000.mp4) |
| 1,000,000 steps (final) | +6 | Win | [Watch video](videos/pong_final.mp4) |

### 6.1 Early Training — 200,000 Steps

At 200,000 steps, the recorded agent obtained a score of −21.

The agent struggled to return the ball effectively and did not score a point during the recorded evaluation game.

This result indicates that the learned policy was still ineffective in this evaluation, despite having completed a substantial number of training steps.

### 6.2 Intermediate Training — 500,000 Steps

At 500,000 steps, the recorded agent achieved a score of −18.

Compared with the earlier checkpoint, the agent demonstrated some ability to return the ball and score points against the opponent.

The improvement relative to the earlier checkpoint suggests that the agent had started learning useful actions, although its performance remained limited.

### 6.3 Final Model — 1,000,000 Steps

The final model achieved a score of **+6** in the recorded evaluation game.

The agent demonstrated improved paddle control and a greater ability to return the ball and compete against the built-in opponent.

This result demonstrates that the trained agent was capable of outperforming the opponent in at least one evaluation game.

However, the positive video score represents a single evaluation episode and should not be interpreted as the agent's average performance across multiple games.

The final evaluation score of +6 and the final training moving average of −3.65 represent different performance measurements. The training scores were collected using epsilon-greedy exploration and an evolving policy, whereas the evaluation score was obtained using a fixed trained model and greedy action selection.

## 7. Discussion

### Learning Progression

Atari Pong presents a more computationally demanding learning problem than CartPole and Lunar Lander because the agent must extract useful information from visual observations rather than directly receiving numerical state variables.

The initial period of poor performance is consistent with the difficulty of learning useful visual representations and control behavior from experience.

As training continued, the moving-average score increased, indicating that the agent developed a more effective strategy.

The results also demonstrate that learning useful behavior from image-based observations may require a substantial number of interactions with the environment.

### Adaptation from CartPole and Lunar Lander

Although the core DQN algorithm remains the same, Atari Pong requires several important modifications:

- **Convolutional neural network:** Replaces the fully connected input architecture to process spatial information from image observations.
- **Image preprocessing:** Reduces observation dimensionality and removes unnecessary color information.
- **Frame stacking:** Provides temporal information that cannot be obtained from a single image.
- **Frame skipping:** Reduces the frequency of agent decisions while allowing actions to persist over multiple emulator frames.
- **Larger replay buffer:** Retains more training experiences for the more complex visual environment.
- **Smaller learning rate:** Encourages smaller parameter updates during convolutional network optimization.
- **Replay-buffer warm-up:** Allows experiences to be collected before optimization begins.
- **Step-based exploration schedule:** Controls the reduction of exploration over a large number of environment interactions.
- **Reward clipping:** Limits the magnitude of rewards used during optimization.
- **Huber loss:** Reduces sensitivity to large temporal-difference errors.
- **Checkpoint saving:** Preserves model progress during the computationally demanding training process.

These modifications were intended to accommodate the increased dimensionality and computational requirements of Atari Pong.

Because multiple changes were introduced together, their individual contributions to the observed learning improvement were not independently measured.

### Performance Fluctuations

Individual game scores varied considerably throughout training.

For example, occasional positive scores were followed by negative scores, even during later stages of training.

These fluctuations may result from differences in gameplay trajectories, imperfect action-value estimates, changes in the learned policy, and the remaining exploration during training.

These are potential explanations rather than experimentally confirmed causes of the observed fluctuations.

The moving-average curve is therefore more informative than any individual game score when assessing overall training progress.

### Comparison with the Random Agent

The DQN agent demonstrated substantial improvement relative to the random-agent baseline.

The random agent obtained a mean score of −20.33 across three games, while the final 20-game training moving average reached −3.65.

Additionally, the final recorded greedy evaluation achieved a positive score of +6.

Together, these results provide evidence that the agent learned useful behavior from pixel-based observations.

However, the random-agent baseline, training moving average, and single-game evaluation score were obtained under different evaluation conditions and should not be interpreted as directly equivalent statistical measurements.

### Computational Requirements

Atari Pong required considerably more computational resources than the numerical-state environments used in Parts 1 and 2.

The convolutional network, image preprocessing operations, and storage of image-based experiences increased the computational and memory requirements of the experiment.

Google Colab GPU acceleration was used to support training, while model checkpoints were saved to Google Drive to preserve progress.

### Experimental Limitations

Although the final model showed clear improvement, its final training moving-average score remained negative.

Therefore, the results demonstrate meaningful learning but do not establish that the Pong environment was fully solved.

Additional limitations include:

- The random-agent baseline was estimated using only three games.
- The recorded video results represent only one evaluation game per checkpoint.
- All recorded checkpoint evaluations used the same reset seed.
- Not all random-number generators were explicitly seeded, which may affect exact reproducibility.
- Multiple hyperparameters were selected together without independently evaluating their individual effects.
- The saved checkpoints contain model weights, optimizer state, and training progress, but do not preserve the complete replay buffer or all random-number generator states.

Consequently, resuming training from a checkpoint may not reproduce the exact trajectory of an uninterrupted training run.

A more comprehensive evaluation would involve running each checkpoint over multiple independent episodes and random seeds, then reporting the mean, standard deviation, and win rate.

Additional training and hyperparameter experiments could potentially improve performance further, although continued improvement is not guaranteed.

## 8. Repository Contents

```text
03_Pong/
├── figures/
│   └── learning_curve.png
├── results/
│   └── scores.csv
├── videos/
│   ├── pong_200000.mp4
│   ├── pong_500000.mp4
│   └── pong_final.mp4
├── Pong_DQN.ipynb
└── README.md
```

The notebook contains the DQN implementation, image preprocessing, training procedure, checkpoint evaluation, and learning curve generation.

The `figures` folder contains the training performance visualization, `results` contains the individual game scores recorded during training, and `videos` contains gameplay recordings from intermediate checkpoints and the final model.

### Experiment Files

- [Google Colab Notebook](Pong_DQN.ipynb)
- [Training Scores](results/scores.csv)
- [Learning Curve](figures/learning_curve.png)
- [Evaluation at 200,000 Steps](videos/pong_200000.mp4)
- [Evaluation at 500,000 Steps](videos/pong_500000.mp4)
- [Final Agent Evaluation](videos/pong_final.mp4)

## 9. Tools and Libraries

- Python
- Google Colab
- Google Drive
- PyTorch
- Gymnasium
- Arcade Learning Environment (ALE)
- NumPy
- Matplotlib
- Pandas
- ImageIO

## 10. Conclusion

The Atari Pong experiment demonstrated the application of Deep Q-Learning to image-based reinforcement learning.

Using a convolutional Q-network, experience replay, a target network, and epsilon-greedy exploration, the agent learned directly from stacked game frames.

Over 1,000,000 training steps, performance improved substantially relative to the random-agent baseline.

The final 20-game moving-average training score reached **−3.65**, compared with the random-agent mean score of **−20.33**.

The highest individual training score reached **+17**, while the final recorded greedy evaluation achieved a positive score of **+6**.

Although the final model demonstrated the ability to win an evaluation game, the negative training moving average indicates that consistently positive performance had not yet been established.

These results demonstrate meaningful learning while highlighting the computational demands, performance variability, and evaluation challenges associated with Deep Reinforcement Learning in visual environments.

Additional experiments across multiple evaluation episodes, random seeds, and training configurations would provide a more comprehensive assessment of the agent's performance and reproducibility.
