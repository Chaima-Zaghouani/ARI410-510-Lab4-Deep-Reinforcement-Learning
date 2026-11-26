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
- 600 training episodes for each of two random seeds (0 and 1)

**Results:**

Both agents improved during training, with each seed reaching high rewards at different stages.

At episode 500, the reported average rewards over the previous 50 episodes were:

| Metric | Seed 0 | Seed 1 |
|---|---:|---:|
| Training episodes per run | 600 | 600 |
| Average reward at episode 500 (last 50 episodes) | 262.0 | 335.5 |

The learning curves use a 20-episode moving average, whereas the reported training statistics above use a 50-episode average.

The two learning curves were not identical. Temporary performance drops occurred even after periods of successful balancing, showing that DQN training does not always improve steadily.

Seed 0 achieved better performance toward the end of training, while seed 1 experienced a substantial late-training decline.

The comparison highlights the importance of evaluating reinforcement learning algorithms across different random seeds rather than relying on a single training run or the highest observed reward.

**Experiment details:** [CartPole README](01_CartPole/README.md)

### Part 2 — LunarLander-v3

**Objective:** Adapt the CartPole DQN implementation to train an agent to land a spacecraft safely.

**Implementation:**

- Fully connected Q-network
- Eight-dimensional state observations
- Four discrete actions
- Experience replay and target network
- Adjusted training hyperparameters
- 800 training episodes using random seed 0

**Results:**

| Metric | Result |
|---|---:|
| Training episodes | 800 |
| Random seed | 0 |
| First episode reaching a 50-episode average of 200 | 361 |
| Maximum 50-episode moving average | 275.48 |
| Final 50-episode moving average | 265.14 |

The agent initially received mostly negative rewards but gradually improved as training progressed.

The 50-episode moving average first reached the 200-point benchmark at episode 361 and finished at 265.14, indicating that the adapted DQN achieved strong training performance on the Lunar Lander task.

The final recorded evaluation episode also demonstrated a successful landing between the two flags.

However, this recording represents only one evaluation episode. Additional independent evaluation episodes would be necessary to quantify the agent's landing success rate.

**Experiment details:** [Lunar Lander README](02_LunarLander/README.md)

### Part 3 — Atari Pong

**Objective:** Train a convolutional DQN agent to play Atari Pong from visual observations.

**Implementation:**

- Convolutional neural network (CNN)
- Four stacked 84 × 84 grayscale frames
- Experience replay
- Target network
- Epsilon-greedy exploration
- 1,000,000 agent-environment interaction steps
- Model checkpoints saved every 100,000 steps

**Results:**

| Metric | Result |
|---|---:|
| Training steps | 1,000,000 |
| Random-agent baseline (mean of 3 games) | −20.33 |
| Final 20-game training average | −3.65 |
| Improvement over random baseline | 16.68 points |
| Highest individual training score | +17 |
| Evaluation score at 200,000 steps | −21 |
| Evaluation score at 500,000 steps | −18 |
| Final recorded evaluation score | +6 |

During the early stages of training, the agent performed similarly to the random-agent baseline.

Its performance gradually improved, particularly during the second half of training. The final 20-game moving-average score reached −3.65, representing an improvement of 16.68 points relative to the random-agent baseline.

The three checkpoint evaluations were conducted using the same environment reset seed of 7 and a greedy action-selection policy without epsilon-greedy exploration.

Although the final moving-average training score remained negative, the final recorded evaluation game achieved a positive score of +6, corresponding to a 21–15 victory.

This positive score represents one evaluation game rather than the average performance across multiple independent games. Therefore, the results demonstrate substantial learning improvement but do not establish consistently winning performance.

**Experiment details:** [Atari Pong README](03_Pong/README.md)

## 2. Comparison of Experiments

| Feature | CartPole-v1 | LunarLander-v3 | Atari Pong |
|---|---|---|---|
| Observation type | Numerical state | Numerical state | Image frames |
| State representation | 4 values | 8 values | 4 × 84 × 84 |
| Action space | 2 actions | 4 actions | 6 actions |
| Network architecture | Fully connected | Fully connected | Convolutional |
| Training duration | 600 episodes × 2 seeds | 800 episodes | 1,000,000 steps |
| Learning outcome | Improved balancing performance with seed-dependent fluctuations | Exceeded the 200-point benchmark | Substantial improvement over random baseline; negative final training average |

CartPole provides a relatively simple environment for investigating DQN learning behavior and random-seed variability.

Lunar Lander introduces a more challenging control problem while retaining a numerical state representation.

Atari Pong requires the agent to process visual observations, making the learning process more computationally demanding.

Together, these experiments show how DQN can be applied to different tasks while requiring adjustments to the network architecture and training configuration.

## 3. Learning Curves

### CartPole-v1

![CartPole DQN Learning Curves](01_CartPole/figures/learning_curves.png)

*Figure 1. CartPole-v1 DQN learning curves showing the 20-episode moving-average reward for two independent training runs (seeds 0 and 1) over 600 episodes.*

The two CartPole agents improved at different rates and experienced temporary performance drops during training.

These fluctuations demonstrate that reinforcement learning performance does not necessarily improve monotonically and that training outcomes can depend on the selected random seed.

### LunarLander-v3

![Lunar Lander DQN Learning Curve](02_LunarLander/figures/learning_curve.png)

*Figure 2. LunarLander-v3 50-episode moving-average reward with zero-reward and 200-point benchmark reference lines.*

The Lunar Lander agent gradually improved from negative rewards, first reached the 200-point benchmark at episode 361, and achieved a final 50-episode moving average of 265.14.

Although temporary fluctuations occurred, the agent maintained strong training performance toward the end of the experiment.

### Atari Pong

![Atari Pong DQN Learning Curve](03_Pong/figures/learning_curve.png)

*Figure 3. Individual Pong training scores, 20-game moving-average score, and random-agent baseline.*

The Pong agent initially performed close to the random-agent baseline of −20.33 before showing gradual improvement over 1,000,000 training steps.

The final 20-game moving-average score reached −3.65, demonstrating substantial improvement despite the remaining negative average.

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

### Experiment Notebooks

- [CartPole DQN Notebook](01_CartPole/CartPole_DQN.ipynb)
- [Lunar Lander DQN Notebook](02_LunarLander/LunarLander_DQN.ipynb)
- [Atari Pong DQN Notebook](03_Pong/Pong_DQN.ipynb)

To reproduce an experiment:

1. Open the corresponding `.ipynb` notebook in Google Colab.
2. Install the required dependencies using the notebook's setup cells.
3. Select an appropriate runtime.
4. Configure Google Drive access and output paths where required.
5. Execute the notebook cells in order.
6. Review the generated training results, plots, and gameplay recordings.

A GPU runtime is recommended for Atari Pong because training a convolutional neural network on image observations is computationally demanding.

**Note:** Atari Pong training may require several hours. Model checkpoints were saved to Google Drive to preserve training progress.

Exact training results may vary due to random initialization, environment interactions, and computational differences.

## 6. Key Findings

The three experiments highlight several important characteristics of Deep Reinforcement Learning.

**Learning improvement:** All three experiments showed improvements in agent performance as training progressed, although the learning curves were not always stable.

**Training variability:** The CartPole experiments demonstrated that two random seeds can produce different learning curves, including temporary performance drops.

**Environment complexity:** Lunar Lander required adjustments to the DQN training configuration, while Atari Pong used a convolutional neural network to process image observations.

**Evaluation:** Learning curves and gameplay videos provide complementary information about agent performance. A successful landing or a positive score in one evaluation game does not necessarily establish consistently successful performance.

**Computational requirements:** Atari Pong required considerably more computational resources than the numerical-state environments because of its image-based observations, convolutional architecture, and extended training duration.

**Experimental limitations:** Lunar Lander and Atari Pong were each investigated using one main training configuration. Additional training runs and independent evaluation episodes would be necessary to assess reproducibility and generalization more thoroughly.

## 7. Final Report

The final report presents the implementation, experimental setup, training results, learning curves, gameplay comparisons, and discussion for all three DQN experiments.

It also includes a comparison of the environments, challenges encountered during the experiments, a work log, experimental limitations, and a declaration of generative AI use.

The report is available in two formats:

- **[Final Report — PDF](report/Lab4_Report_Chaima_Zaghouani.docx.pdf)** — Formatted version of the report.
- **[Final Report — Markdown](report/report.md)** — GitHub-readable version of the report.

Both versions describe the same three experiments and their results.

## 8. Conclusion

This project explored Deep Q-Learning across three environments with different observation spaces, action spaces, and levels of complexity.

The CartPole experiment showed how training outcomes can vary between random seeds, even when the same algorithm and hyperparameters are used. Both agents improved during training but experienced substantial performance fluctuations.

The Lunar Lander experiment demonstrated that the DQN implementation could be adapted to a more challenging control task, achieving a final 50-episode average reward of 265.14 and exceeding the 200-point benchmark.

The Atari Pong experiment extended DQN to image-based observations using a convolutional neural network. After 1,000,000 training steps, the agent improved from a random-agent baseline of −20.33 to a final 20-game training average of −3.65, representing an improvement of 16.68 points.

Although the final recorded Pong evaluation achieved a positive score of +6, consistently winning performance was not established.

Overall, the experiments helped illustrate the importance of training stability, exploration, appropriate network architectures, computational resources, and careful evaluation when applying Deep Reinforcement Learning to different environments.
