# Chef's Hat — Reinforcement Learning Assignment
Student ID: 16844487 | Variant: ID mod 7 = 2 — Sparse / Delayed Reward


## Variant Description

Since `16844487 mod 7 = 2`, this assignment investigates the Sparse / Delayed Reward variant.

Chef's Hat only provides a reward signal at the end of each match (terminal reward), making credit assignment difficult — the agent must learn to associate hundreds of individual card-play decisions with a single outcome signal received much later. This variant explores whether dense reward shaping can overcome this challenge by providing intermediate feedback during play.

## Implementation Note

This project is based on the existing agent_dqn.py implementation provided in the Chef’s Hat Gym repository.

The original DQN agent was modified and extended to satisfy the requirements of the Sparse / Delayed Reward variant.

The modifications include:

Implementation of a dense reward shaping mechanism

Controlled experimental comparison between sparse and shaped reward settings

Structured evaluation pipeline

Additional training visualisations

Statistical comparison against a random baseline

The objective was to analyse whether reward shaping improves learning performance under delayed reward conditions

## Algorithm

Dueling Double DQN with experience replay.


The agent uses a Dueling DQN architecture consisting of a shared feature extraction trunk (256 → 128 units), followed by two separate streams:

A value stream (64 → 1) that estimates the state value.

An advantage stream (64 → 200) that estimates action advantages.

The state representation is a 34-dimensional vector, composed of:

13-dimensional hand rank histogram

13-dimensional board rank histogram

8 additional scalar game features

The action space consists of 200 discrete actions, but at each step, actions are masked to allow only legal moves, preventing invalid selections.

Training uses a replay buffer of 30,000 transitions, sampled randomly to stabilise learning.

A target network is updated using a soft update mechanism with τ = 0.01 per training step to ensure smoother convergence.

Exploration follows an epsilon-greedy strategy with epsilon decay of 0.999 per game, rather than per gradient step, allowing controlled exploration across episodes

Why Dueling Double DQN?  
The large discrete action space (200 actions, most illegal at any given step) benefits from the dueling architecture's ability to learn state value independently of action advantage. Double DQN reduces overestimation bias, which is especially important in a noisy multi-agent environment.



## Experiments

Two conditions trained and evaluated against 3 RandomAgents:

### Condition 1 — Terminal Reward (sparse baseline)
Reward given only at match end:
- 1st place: +10
- 2nd place: +2
- 3rd place: −1
- 4th place: −3

### Condition 2 — Dense Reward (shaped)
Same terminal reward plus per-step shaping signal:
- +0.05 × cards played per action (to encourage hand reduction)
- −0.05 for passing (mild penalty)
- −0.005 per step (time pressure)



### Experimental Results (Reward Comparison)

Under the terminal sparse reward setting, the agent achieved an evaluation win rate of 0.120, which is below the random baseline of 0.250, indicating that learning was ineffective when rewards were only provided at the end of the match.

Under the dense (reward-shaped) setting, the agent achieved a significantly higher evaluation win rate of 0.445, compared to the same random baseline of 0.250.

This represents a performance gain of +0.325 due to reward shaping, demonstrating that additional intermediate feedback substantially improves learning speed and final policy quality in delayed-reward environments.
Dense reward shaping achieves 44.5% win rate, nearly 4× the terminal-only agent and 78% above the random baseline. This strongly demonstrates that intermediate reward signals are critical for credit assignment under sparse/delayed reward conditions.

Training curves show the dense agent begins improving from ~game 800 onward, while the terminal agent shows minimal learning throughout — consistent with the hypothesis that sparse rewards alone are insufficient for convergence within 1000 games.


## How to Run

### 1. Install dependencies
install python version 3.11 

git clone https://github.com/Vamsikrishn-a/7043scn-task-2
cd ChefsHatGYM

pip install tensorflow numpy matplotlib ChefsHatGYM


### 3. Run the experiment


cd ChefsHatGYM/src
python agents/agent_dqn.py --games 1000 --eval 200


Arguments:

The training script includes configurable arguments to control the experimental setup.

The --games argument specifies the number of training games per experimental condition. The default value is 1000 games, which provides sufficient interaction for the agent to learn stable behaviour.

The --eval argument specifies the number of evaluation games per condition. The default value is 200 games, ensuring that performance metrics such as win rate are statistically reliable and not overly influenced by randomnes
Quick smoke-test:

python agents/agent_dqn.py --games 500 --eval 100



## Output Structure

Each run creates a timestamped folder:


experiment_outputs/
└── run_YYYYMMDD_HHMMSS/
    ├── terminal/
    │   ├── training/
    │   │   └── training_summary.png     4-panel: reward, win rate bars, position histogram, loss
    │   └── evaluation/
    ├── dense/
    │   ├── training/
    │   │   └── training_summary.png
    │   └── evaluation/
    └── eval_summary.png                 3-panel comparison: cumulative win rate, bar chart, scatter


### Plot descriptions

`training_summary.png` (per condition, 4 panels):
1. Smoothed reward per game
2. Win rate bar chart per 100-game block (green = above baseline, red = below)
3. Finishing position distribution histogram
4. TD loss curve

`eval_summary.png` (comparison, 3 panels):
1. Cumulative win rate over evaluation games — both conditions vs random baseline
2. Overall win rate bar chart — Terminal vs Dense vs Random
3. Finishing position scatter plot with jitter — spread of outcomes per condition



## Interpreting Results

- Win rate > 0.25 = beating the random baseline (4-player game, random = 25%)
- The `eval_summary.png` comparison plot is the primary result figure
- Training curves in `training_summary.png` show learning progression — look for win rate bars turning green in later blocks
- Dense reward agent should show improvement from ~game 700–800 onward; terminal agent learns much more slowly

---

## Limitations

- Evaluated against random opponents only — performance may degrade against learned/strategic opponents due to non-stationarity
- 1000–1500 training games is relatively short; longer training would likely improve terminal reward performance
- Reward shaping values (+0.05, −0.05, −0.005) were set manually; systematic tuning could improve results further
- No recurrent architecture — agent has no memory across turns within a hand, relying only on current observation
