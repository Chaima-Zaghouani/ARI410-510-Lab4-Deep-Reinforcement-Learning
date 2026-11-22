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

Both agents improved during training, with each seed reaching high rewards at different stages.

However, their learning curves were not identical. Temporary performance drops occurred even after periods of successful balancing, showing that DQN training does not always improve steadily.

The comparison highlights the importance of evaluating reinforcement learning algorithms across different random seeds rather than relying on a single training run.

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

The agent initially received mostly negative rewards but gradually improved as training progressed.

The 50-episode moving average first reached 200 at episode 361 and finished at 265.14, indicating that the adapted DQN achieved strong performance on the Lunar Lander task.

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

During the early stages of training, the agent performed similarly to the random baseline.

Its performance gradually improved, particularly during the second half of training. Although the final moving-average training score remained negative, the final recorded evaluation game achieved a positive score of +6.

This positive score represents one evaluation game rather than the average performance across multiple games.

**Experiment details:** [Atari Pong README](03_Pong/README.md)

## 2. Comparison of Experiments

| Feature | CartPole-v1 | LunarLander-v3 | Atari Pong |
|---|---|---|---|
| Observation type | Numerical state | Numerical state | Image frames |
| State representation | 4 values | 8 values | 4 × 84 × 84 |
| Action space | 2 actions | 4 actions | 6 actions |
| Network architecture | Fully connected | Fully connected | Convolutional |
| Training duration | 600 episodes × 2 seeds | 800 episodes | 1,000,000 steps |
| Learning outcome | Improved balancing performance | Exceeded 200-point benchmark | Improved over random baseline |

CartPole provides a relatively simple environment for investigating DQN learning behavior and random-seed variability.

Lunar Lander introduces a more challenging control problem while retaining a numerical state representation.

Atari Pong requires the agent to process visual observations, making the learning process more computationally demanding.

Together, these experiments show how DQN can be applied to different tasks while requiring adjustments to the network architecture and training configuration.

## 3. Learning Curves

### CartPole-v1

![CartPole DQN Learning Curves](01_CartPole/figures/learning_curves.png)

The two CartPole agents improved at different rates and experienced temporary performance drops during training.

### LunarLander-v3

![Lunar Lander DQN Learning Curve](02_LunarLander/figures/learning_curve.png)

The Lunar Lander agent gradually improved from negative rewards and reached a final 50-episode moving average of 265.14.

### Atari Pong

![Atari Pong DQN Learning Curve](03_Pong/figures/learning_curve.png)

The Pong agent initially performed close to the random baseline before showing gradual improvement over 1,000,000 training steps.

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
│   ├── Lab4_Report_Chaima_Zaghouani.docx.pdf
│   └── report.md
│
├── .gitignore
└── README.md
```

### Folder Descriptions

- **`01_CartPole/`** — DQN implementation, training results, learning curves, and gameplay videos for two random seeds.
- **`02_LunarLander/`** — Adapted DQN implementation, training results, learning curve, and gameplay recordings.
- **`03_Pong/`** — Convolutional DQN implementation, training scores, learning curve, and checkpoint evaluation videos.
- **`report/`** — Final lab report in PDF and Markdown formats.

## 5. Running the Experiments

All experiments were developed and executed using Google Colab.

To reproduce an experiment:

1. Open the corresponding `.ipynb` notebook in Google Colab.
2. Install the required dependencies using the notebook's setup cells.
3. Select an appropriate runtime.
4. Execute the notebook cells in order.
5. Review the generated training results, plots, and gameplay recordings.

A GPU runtime is recommended for Atari Pong because training a convolutional neural network on image observations is computationally demanding.

**Note:** Atari Pong training may require several hours. Model checkpoints are saved to Google Drive to preserve training progress.

## 6. Key Findings

The three experiments highlight several important characteristics of Deep Reinforcement Learning.

**Learning improvement:** All three environments showed improvements in agent performance as training progressed.

**Training variability:** The CartPole experiments demonstrated that two random seeds can produce different learning curves, including temporary performance drops.

**Environment complexity:** Lunar Lander required adjustments to the DQN training configuration, while Atari Pong required a convolutional neural network to process image observations.

**Evaluation:** Learning curves and gameplay videos provide complementary information about agent performance. A positive score in one evaluation game does not necessarily indicate consistently positive average performance.

**Computational requirements:** Atari Pong required considerably more training steps and computational resources than the numerical-state environments.

## 7. Final Report

The final report presents the implementation, experimental setup, training results, learning curves, gameplay comparisons, and discussion for all three DQN experiments.

It also includes a comparison of the environments, challenges encountered during the experiments, and a declaration of generative AI use.

The report is available in two formats:

- **[Final Report — PDF](report/Lab4_Report_Chaima_Zaghouani.docx.pdf)** — Formatted version of the report.
- **[Final Report — Markdown](report/report.md)** — GitHub-readable version of the report.

Both versions describe the same three experiments and their results.

## 8. Conclusion

This project explored Deep Q-Learning across three environments with different observation spaces, action spaces, and levels of complexity.

The CartPole experiment showed how training outcomes can vary between random seeds, even when the same algorithm and hyperparameters are used.

The Lunar Lander experiment demonstrated that the DQN implementation could be adapted to a more challenging control task, achieving a final 50-episode average reward of 265.14.

The Atari Pong experiment extended DQN to image-based observations using a convolutional neural network. After 1,000,000 training steps, the agent performed substantially better than the random baseline, although its final training average remained negative.

Overall, the experiments helped illustrate the importance of training stability, exploration, appropriate network architectures, and careful evaluation when applying Deep Reinforcement Learning to different environments.
