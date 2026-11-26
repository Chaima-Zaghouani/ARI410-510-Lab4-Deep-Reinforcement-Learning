# ARI 510 Lab 4 Report — Deep Reinforcement Learning

**Chaima Zaghouani**  
University of Michigan–Flint · Graduate Section · Fall 2026

**GitHub Repository:**  
https://github.com/Chaima-Zaghouani/ARI410-510-Lab4-Deep-Reinforcement-Learning

The repository contains the Google Colab notebooks, training results, learning curves, and recorded gameplay videos for CartPole-v1, LunarLander-v3, and Atari Pong.

## 1. Introduction

For this lab, I trained Deep Q-Network (DQN) agents on CartPole, Lunar Lander, and Atari Pong using Google Colab. I wanted to see how the same basic learning method behaves when the task changes from balancing a pole to landing a spacecraft and, finally, playing a game from screen images. I kept the training curves and gameplay recordings because a final score alone does not show how an agent learned.

## 2. CartPole-v1: Comparing Two Seeds

I trained the CartPole agent for 600 episodes with seed 0 and repeated the experiment with seed 1. Both runs used a learning rate of 0.001, discount factor of 0.99, replay capacity of 10,000, batch size of 32, and a target-network update every 500 steps. Epsilon decayed by a factor of 0.99 per episode, with a minimum of 0.1.

![CartPole learning curves](../01_CartPole/figures/learning_curves.png)

*Figure 1. CartPole 20-episode moving-average rewards for seeds 0 and 1.*

Both agents improved, but they did not learn at the same pace. Figure 1 shows the 20-episode moving-average reward for both seeds. Separately, at episode 500, the average reward over the previous 50 episodes was 262.0 for seed 0 and 335.5 for seed 1. What stood out to me was that neither curve increased smoothly. Seed 0 reached a high-reward period and then dropped sharply; seed 1 also lost performance late in training. This is why I would not judge DQN from only one seed or from its best episode.

I also compared the gameplay recordings at episodes 0, 200, 400, and the final evaluation for both seeds. At the beginning, neither agent could balance the pole for very long, especially seed 1, which lasted only 9 steps. As training progressed, the agents became better at adjusting the cart's position to keep the pole upright. By episode 400, seed 1 completed 500 steps, while seed 0 lasted 184 steps. Interestingly, the final recordings showed the opposite result: seed 0 maintained balance for the full 500 steps, while seed 1 lasted only 97 steps. This difference was particularly noticeable because seed 1 had previously performed very well. It helped me understand that DQN performance can fluctuate even after an agent has learned a useful policy. The temporary drops in the learning curves could be related to changes in replay samples, Q-value estimates, target-network updates, or continued exploration, although the recordings alone cannot establish the exact cause.

## 3. LunarLander-v3: Adapting the DQN

For Lunar Lander, I kept the main DQN idea but adjusted the training settings to suit a more difficult task. The state has eight numerical values and the agent chooses among four actions. I trained one run with seed 0 for 800 episodes.

| Setting | CartPole | Lunar Lander |
|---|---:|---:|
| Learning rate | 0.001 | 0.0005 |
| Replay capacity | 10,000 | 50,000 |
| Batch size | 32 | 64 |
| Target update | 500 steps | 1,000 steps |
| Minimum epsilon | 0.10 | 0.05 |
| Epsilon decay | 0.99 | 0.995 |

I used a larger replay buffer and batch size to handle more varied experiences. I also reduced the learning rate and slowed epsilon decay. These were practical design choices; I did not run a separate ablation experiment to determine which change mattered most.

![Lunar Lander learning curve](../02_LunarLander/figures/learning_curve.png)

*Figure 2. LunarLander-v3 50-episode moving-average reward with zero-reward and 200-point benchmark reference lines.*

At the start, the rewards were mostly negative. The 50-episode average first reached 200 at episode 361, peaked at 275.48, and finished at **265.14**. I consider this a successful adaptation because the final average was well above the 200-point reference. There were still fluctuations, but the agent maintained strong performance toward the end. Because I trained only one seed, these results do not establish reproducibility across different random seeds.

I also compared the gameplay recordings from episodes 0, 200, 400, 600, and the final evaluation. In the first recording, the lander descended quickly and reached the ground without much control. By episode 200, it was making more adjustments, but it spent a long time moving around the landing area instead of settling down. The behavior became more controlled in the later recordings. At episodes 400 and 600, the lander approached the landing zone more directly and came to rest near the flags. In the final video, it descended toward the center of the landing area and settled near the target. Comparing these recordings with the learning curve helped me see that the improvement was not only in the reward values, but also in how the agent controlled its descent and position.

## 4. Atari Pong: Learning from Images

Pong was the most demanding part of the lab. Instead of receiving a small numerical state, the agent processed four stacked 84 × 84 grayscale frames using a convolutional DQN. I trained it for **1,000,000 steps** with a replay buffer of 100,000, batch size 32, learning rate 0.0001, and discount factor 0.99. Training began after 50,000 warm-up steps. The network was updated every four steps, the target network every 1,000 steps, and epsilon decreased from 1.0 to 0.01 over 150,000 steps. I saved checkpoints every 100,000 steps.

![Pong learning curve](../03_Pong/figures/learning_curve.png)

*Figure 3. Individual Pong scores, 20-game average, and random-agent baseline.*

For roughly the first 200,000 steps, the scores stayed near the random-agent baseline, which had a mean score of −20.33 across three games. Improvement appeared gradually and became clearer in the second half of training. The final 20-game moving-average score was **−3.65 at step 997,071**, an improvement of approximately 16.68 points relative to the random-agent baseline. The highest individual training score was +17. The final training average was still negative, so I would describe the result as substantial improvement, not consistently winning performance.

The three checkpoint evaluations used the same environment reset seed of 7 and greedy action selection without epsilon-greedy exploration.

| Model checkpoint | Score in recorded game |
|---|---:|
| 200,000 steps | −21 |
| 500,000 steps | −18 |
| Final, 1,000,000 steps | +6 |

I also compared the gameplay recordings at 200,000, 500,000, and 1,000,000 training steps. At 200,000 steps, the agent struggled to follow and return the ball, losing the game 21–0. By 500,000 steps, its behavior had started to improve. It was able to return some shots and scored 3 points, although it still missed many returns and lost 21–3. The final recording showed a much stronger policy. The agent returned the ball more effectively and won the game 21–15, giving a final reward of +6. Comparing these videos helped me see how the agent gradually learned to play Pong rather than simply selecting ineffective actions. However, this positive result came from one evaluation game, while the final 20-game training average was still −3.65. Therefore, I cannot conclude that the agent would consistently win without evaluating it over more games.

## 5. Comparing the Three Experiments

| Feature | CartPole | Lunar Lander | Pong |
|---|---|---|---|
| Input | 4 numerical values | 8 numerical values | 4 stacked images |
| Actions | 2 | 4 | 6 |
| Network | Fully connected | Fully connected | Convolutional |
| Training | 600 episodes × 2 seeds | 800 episodes | 1,000,000 steps |
| Main observation | Seed-dependent drops | Strong final average | Gradual improvement; negative final training average |

CartPole gave the clearest example of how two runs with the same settings can behave differently. Lunar Lander required changes to the training configuration, but it eventually reached a strong average reward. Pong needed much more interaction and computation before the agent began to outperform random play. Across all three tasks, I found moving averages more useful than individual scores, while the videos helped connect the numbers to actual gameplay.

The main difference between the experiments was not just the number of actions, but also the information available to the agent. CartPole and Lunar Lander provided numerical observations, so fully connected networks were sufficient to process their states. Pong was different because the agent had to identify the ball and paddles from images and understand their movement over time. This required a convolutional network and frame stacking. I also noticed that the amount of training needed increased significantly. While CartPole and Lunar Lander showed improvement over hundreds of episodes, Pong required hundreds of thousands of steps before its performance began to move clearly above the random baseline.

## 6. Challenges and Work Log

| Stage | What I did and learned |
|---|---|
| CartPole | Trained two seeds, compared their curves, and kept videos from different stages. The late reward drops reminded me that learning is not always stable. |
| Lunar Lander | Adapted the CartPole code, adjusted the replay and exploration settings, and used the saved reward CSV to verify the final averages. |
| Pong | Ran a long GPU training session, saved checkpoints to Google Drive, plotted the scores, and recorded three evaluation videos. |
| Documentation | Organized the notebooks, figures, CSV files, and videos on GitHub and corrected relative image paths in the READMEs. |

One challenge I encountered was understanding why the CartPole agents sometimes performed worse after reaching high rewards. Comparing the two seeds helped me see that a good result at one point in training does not guarantee stable performance. For Lunar Lander, I wanted to make sure the final reward values were correct, so I checked the saved CSV rather than estimating them from the plot. During Pong, I also encountered an FFmpeg warning when saving the gameplay videos. The videos were still generated successfully, so I checked the output files before deciding whether the warning required any changes. Finally, when organizing my GitHub repository, some figures did not appear in the Markdown report. I corrected the relative image paths so the learning curves could be displayed properly.

## 7. Use of Generative AI

I used ChatGPT to help me understand parts of the DQN workflow, interpret training curves, troubleshoot documentation and plotting issues, and edit the wording and organization of the report. I used the course starter code as the basis for the experiments and ran the training in Google Colab. The results reported here come from the recorded outputs, not from generated or simulated scores. I reviewed the explanations and remain responsible for the submitted work.

### AI Use by Phase

| Phase | Used AI? | How (mode + what I asked) | How I checked / corrected / overrode it |
|---|---|---|---|
| Planning & understanding | Yes | Asked ChatGPT questions about DQN, the differences between the three environments, and how to organize the lab work. | Compared the explanations with the assignment instructions and kept the professor's required experiments. |
| Coding and debugging | Yes | Used ChatGPT interactively to understand the starter code, Colab setup, plotting, and GitHub file paths. | Ran the notebooks myself, checked execution outputs, and retained the working code and recorded results. |
| Analysis & interpretation | Yes | Asked for help interpreting reward curves, seed variability, and the difference between training averages and individual video scores. | Checked statements against the CSV results, graphs, and training logs; kept the single-game Pong score separate from the average. |
| Report writing, formatting, editing | Yes | Used ChatGPT to help draft, revise, and format the README files and this report. | Reviewed the wording, corrected numerical claims, and checked that the report matched the experiment outputs. |

## 8. Conclusion

The biggest lesson from this lab was that DQN progress is easier to understand when I look at several kinds of evidence together. CartPole improved but showed large differences between seeds. Lunar Lander reached a final 50-episode average of 265.14. Pong progressed from approximately random performance to a much stronger agent after one million steps, with a final 20-game training average of −3.65 and a score of +6 in the final recorded evaluation game. The negative training average and the single positive evaluation score do not establish consistent winning performance. The learning curves and checkpoint videos made those differences visible without treating one good game as proof of consistent performance.
