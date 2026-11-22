# ARI 510 Lab 4 Report — Deep Reinforcement Learning

**Chaima Zaghouani**  
University of Michigan–Flint · Graduate Section · Fall 2026

## 1. Introduction

For this lab, I trained Deep Q-Network (DQN) agents on CartPole, Lunar Lander, and Atari Pong using Google Colab. I wanted to see how the same basic learning method behaves when the task changes from balancing a pole to landing a spacecraft and, finally, playing a game from screen images. I kept the training curves and gameplay recordings because a final score alone does not show how an agent learned.

## 2. CartPole-v1: Comparing Two Seeds

I trained the CartPole agent for 600 episodes with seed 0 and repeated the experiment with seed 1. Both runs used a learning rate of 0.001, discount factor of 0.99, replay capacity of 10,000, batch size of 32, and a target-network update every 500 steps. Epsilon decayed by a factor of 0.99 per episode, with a minimum of 0.1.

![CartPole learning curves](../01_CartPole/figures/learning_curves.png)

*Figure 1. CartPole training curves for the two seeds.*

Both agents improved, but they did not learn at the same pace. At episode 500, the average reward over the previous 50 episodes was 262.0 for seed 0 and 335.5 for seed 1. What stood out to me was that neither curve increased smoothly. Seed 0 reached a high-reward period and then dropped sharply; seed 1 also lost performance late in training. This is why I would not judge DQN from only one seed or from its best episode.

I also saved initial and later gameplay videos for both seeds. The reward curves support the conclusion that balancing improved during training, although the precise movements in each video should be checked against the recordings before describing them in detail. The sudden drops could be related to changing replay samples, imperfect Q-value estimates, target-network updates, or continued exploration. The curves alone do not identify a single cause.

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


*Figure 2. Lunar Lander reward and 50-episode moving average.*

At the start, the rewards were mostly negative. The 50-episode average first reached 200 at episode 361, peaked at 275.48, and finished at **265.14**. I consider this a successful adaptation because the final average was well above the 200-point reference. There were still fluctuations, but the agent maintained strong performance toward the end. I recorded a final gameplay video; any detailed description of that particular landing should be checked against the video rather than inferred from the average reward.

## 4. Atari Pong: Learning from Images

Pong was the most demanding part of the lab. Instead of receiving a small numerical state, the agent processed four stacked 84 × 84 grayscale frames using a convolutional DQN. I trained it for **1,000,000 steps** with a replay buffer of 100,000, batch size 32, learning rate 0.0001, and discount factor 0.99. Training began after 50,000 warm-up steps. The network was updated every four steps, the target network every 1,000 steps, and epsilon decreased from 1.0 to 0.01 over 150,000 steps. I saved checkpoints every 100,000 steps.

![Pong learning curve](../03_Pong/figures/learning_curve.png)

*Figure 3. Individual Pong scores, 20-game average, and random-agent baseline.*

For roughly the first 200,000 steps, the scores stayed near the random-agent baseline of about −20. Improvement appeared gradually and became clearer in the second half of training. Near the end, the 20-game average was around −4; the log reported **−3.6 at step 997,071**. The average was still negative, so I would describe the result as substantial improvement, not consistently winning performance.

| Model checkpoint | Score in recorded game |
|---|---:|
| 200,000 steps | −21 |
| 500,000 steps | −18 |
| Final, 1,000,000 steps | +6 |

The checkpoint videos give another view of this progress. The 200,000-step agent lost 21–0, the 500,000-step agent managed to score some points, and the final recorded game ended at +6. I was especially interested in the difference between the **positive final video score** and the **negative final training average**. The +6 result is only one evaluation game; I would need several evaluation games to claim the agent wins reliably.

The FFmpeg warning during video export concerned resizing the frame height for video compatibility. It did not stop the MP4 files from being saved.

## 5. Comparing the Three Experiments

| Feature | CartPole | Lunar Lander | Pong |
|---|---|---|---|
| Input | 4 numerical values | 8 numerical values | 4 stacked images |
| Actions | 2 | 4 | 6 |
| Network | Fully connected | Fully connected | Convolutional |
| Training | 600 episodes × 2 seeds | 800 episodes | 1,000,000 steps |
| Main observation | Seed-dependent drops | Strong final average | Slow but clear improvement |

CartPole gave the clearest example of how two runs with the same settings can behave differently. Lunar Lander required changes to the training configuration, but it eventually reached a strong average reward. Pong needed much more interaction and computation before the agent began to outperform random play. Across all three tasks, I found moving averages more useful than individual scores, while the videos helped connect the numbers to actual gameplay.

## 6. Challenges and Work Log

| Stage | What I did and learned |
|---|---|
| CartPole | Trained two seeds, compared their curves, and kept videos from different stages. The late reward drops reminded me that learning is not always stable. |
| Lunar Lander | Adapted the CartPole code, adjusted the replay and exploration settings, and used the saved reward CSV to verify the final averages. |
| Pong | Ran a long GPU training session, saved checkpoints to Google Drive, plotted the scores, and recorded three evaluation videos. |
| Documentation | Organized the notebooks, figures, CSV files, and videos on GitHub and corrected relative image paths in the READMEs. |

This is a summary of the work documented in my notebooks and repository, not a date-by-date diary. I should add actual dates or any additional failed attempts from my own notes if the submission requires them.

## 7. Use of Generative AI

I used ChatGPT to help me understand parts of the DQN workflow, interpret training curves, troubleshoot documentation and plotting issues, and edit the wording and organization of the report. I used the course starter code as the basis for the experiments and ran the training in Google Colab. The results reported here come from the recorded outputs, not from generated or simulated scores. I reviewed the explanations and remain responsible for the submitted work.

*Before submission, I will check this statement against the disclosure format required by the course and add any other AI assistance I used.*

### AI Use by Phase

| Phase | Used AI? | How (mode + what I asked) | How I checked / corrected / overrode it |
|---|---|---|---|
| Planning & understanding | Yes | Asked ChatGPT questions about DQN, the differences between the three environments, and how to organize the lab work. | Compared the explanations with the assignment instructions and kept the professor's required experiments. |
| Coding and debugging | Yes | Used ChatGPT interactively to understand the starter code, Colab setup, plotting, and GitHub file paths. | Ran the notebooks myself, checked execution outputs, and retained the working code and recorded results. |
| Analysis & interpretation | Yes | Asked for help interpreting reward curves, seed variability, and the difference between training averages and individual video scores. | Checked statements against the CSV results, graphs, and training logs; kept the single-game Pong score separate from the average. |
| Report writing, formatting, editing | Yes | Used ChatGPT to help draft, revise, and format the README files and this report. | Reviewed the wording, corrected numerical claims, and checked that the report matched the experiment outputs. |

## 8. Conclusion

The biggest lesson from this lab was that DQN progress is easier to understand when I look at several kinds of evidence together. CartPole improved but showed large differences between seeds. Lunar Lander reached a final 50-episode average of 265.14. Pong progressed from approximately random performance to a much stronger agent after one million steps, although its final average was still below zero. The learning curves and checkpoint videos made those differences visible without treating one good game as proof of consistent performance.
