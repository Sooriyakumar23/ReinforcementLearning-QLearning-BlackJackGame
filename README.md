# Blackjack Q-Learning Agent

A tabular Q-learning agent that learns to play Blackjack using the [Gymnasium](https://gymnasium.farama.org/) `Blackjack-v1` environment, following the rules from Sutton & Barto's *Reinforcement Learning: An Introduction*.

The agent trains for 100,000 episodes, learns a Q-value for every `(player_sum, dealer_card, usable_ace)` state-action pair, and prints a summary of training performance along with the final Q-table.

This has been tested and verified to run cleanly with the dependency versions pinned in `requirements.txt`.

## Project structure

```
blackjack-q-learning/
├── blackjack_q_learning.py   # training script
├── requirements.txt          # pinned dependency versions
└── README.md                 # this file
```

## Prerequisites

- Python 3.10 or newer (tested on 3.12)
- `pip` (comes bundled with Python)

Check your Python version:

```bash
python3 --version
```

## 1. Create a virtual environment

A virtual environment keeps this project's dependencies isolated from the rest of your system's Python packages.

**macOS / Linux**

```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows (PowerShell)**

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

**Windows (Command Prompt)**

```cmd
python -m venv venv
venv\Scripts\activate.bat
```

Once activated, your terminal prompt should be prefixed with `(venv)`. Every `pip install` and `python` command below should be run with the environment active.

## 2. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

This installs:

| Library | Purpose |
|---|---|
| `gymnasium` | Provides the `Blackjack-v1` RL environment and the `RecordEpisodeStatistics` wrapper |
| `numpy` | Q-table storage (`defaultdict` of arrays) and numeric operations (`argmax`, `max`) |
| `matplotlib` | Plotting training curves and the learned policy/value surfaces |
| `seaborn` | Heatmap visualization of the learned policy |
| `tqdm` | Progress bar during the 100,000-episode training loop |

## 3. Run the script

```bash
python blackjack_q_learning.py
```

You'll see a `tqdm` progress bar advance through 100,000 episodes (takes roughly 10–15 seconds on a typical machine), followed by a printed summary:

```
Training finished.
Final epsilon: 0.1000
Average reward: -0.16
Average episode length: 1.48
Average training error: -0.04
[ 0.42  -0.85 ]                    # Q(20, 10, no usable ace) -> [Q(stand), Q(hit)]
defaultdict(..., {...})            # the full learned Q-table
```

A negative average reward (around -0.15 to -0.20) is expected — the house edge in Blackjack means even an optimally-playing agent loses slightly more often than it wins. The key check that the agent learned correctly: for a state like `(20, 10, False)` (player has a hard 20, dealer shows 10), `Q(stand)` should clearly be higher than `Q(hit)` — standing on 20 is textbook-correct basic strategy.

## 4. (Optional) Deactivate the environment when done

```bash
deactivate
```

## Notes

- The hyperparameters (`learning_rate=0.01`, `n_episodes=100_000`, `discount_factor=0.95`, `start_epsilon=1.0` decaying to `final_epsilon=0.1`) are tuned for a quick, decent agent. For a closer-to-optimal policy, increase `n_episodes` by 10x and lower `learning_rate` to `0.001` — training time will scale roughly linearly.
- This script as written does not call `plt.show()` or render any plots — it only prints results to the console. If you'd like the training curves and policy heatmaps from the original tutorial, those plotting blocks can be added back in.
- Re-running the script trains a brand new agent from scratch each time (the Q-table isn't saved to disk in this version).

## Source

Adapted from the official Gymnasium tutorial: [Solving Blackjack with Tabular Q-Learning](https://gymnasium.farama.org/tutorials/training_agents/blackjack_q_learning/) (Author: Till Zemann, MIT License).
