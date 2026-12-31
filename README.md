# CMLEGT

**If everyone gets to use the same AI, why help train it?**

Training a model costs time and computing power. For my final year project at the National University of Singapore, I built CMLEGT to test which rewards keep teams contributing.

In **Payoff**, a follow-up experiment, 100 teams can do the full job, do part of it or send a cheap, low-quality update. Each round, choices that earn more points after costs tend to spread.

[![The bare minimum earns 7 points. After 40 rounds, full effort averages 3% when it earns 6 points, 49% when it earns 7 and 96% when it earns 8.](payoff/comparison.svg)](payoff/index.html)

Doing the bare minimum earns 7 points. Raising the pay for full effort from 7 to 8 nearly doubles its share, **from 49% to 96%**.

[Open the demo file](payoff/index.html), choose **Download raw file**, then open it in your browser. Press **Replay** to watch all 40 rounds. It works offline.

<details>
<summary>Why does a tie give 49% instead of 33%?</summary>

At the start, 33% choose full effort, 33% choose partial effort and 34% do the bare minimum. Partial effort earns only 3 points. As it fades, the two choices that pay 7 split the group almost evenly on average.

The tie looks different from run to run. At round 40, the share choosing full effort ranged from 23% to 75% across 100 simulations. Open **Try your own reward** in the demo to see all 100 runs.

</details>

## The dissertation

*Incentivizing Collaboration in Machine Learning Agents*

Teoh Jun Jie · BComp dissertation, CP4101 · NUS School of Computing · 2024/25

Chapter 5 studies a model that recognises handwritten digits. When all teams received [equal rewards](examples/configs/ch5_s4_free_rider_problem_config.json), teams could save computing time by letting others do the work. [Rewarding useful contributions](examples/configs/ch5_s4_reward_shapley_config.json) encouraged cooperation. Adding [penalties based on past behaviour](examples/configs/ch5_s4_combined_config.json) helped it spread faster in the examples studied. Penalties alone gave inconsistent results.

Payoff uses the same costs in a separate 40-round simulation. It assumes we can identify full effort perfectly and afford the bonus. The percentages measure simulated choices. There is no model training in this experiment.

## Run it yourself

CMLEGT stands for *Collaborative Machine Learning with Evolutionary Game Theory*. The [simulator](simulation/simulator.py) tracks three strategies called honest, withholding and adversarial. The [reward](mechanisms/reward.py), [cost](mechanisms/cost.py) and [penalty](mechanisms/punishment.py) rules determine how much each earns. The [training integration](ml/integration.py) can update those rules with feedback from a model.

<details>
<summary>Rebuild the demo and README figure with Python 3.11 and NumPy</summary>

```sh
git clone https://github.com/junjieteoh/CMLEGT_Framework.git
cd CMLEGT_Framework
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==1.26.4
python -m payoff.build
```

The [experiment](payoff/sweep.py) tests 17 bonuses from 0 to 16, each with the same 100 random seeds. Each team gets 10 points before costs. Full effort costs 15, partial effort costs 7 and the bare minimum costs 3. Only full effort receives the bonus.

The [builder](payoff/build.py) writes `payoff/index.html` and `payoff/comparison.svg`. The demo includes a CSV download with the average probability of each strategy for every bonus and round.

</details>

<details>
<summary>Run the original research examples</summary>

From the repository root with the virtual environment active, install the [research dependencies](requirements.txt) and run the [basic example](examples/01_basic_egt_simulation.py).

```sh
python -m pip install -r requirements.txt
make run-basic
```

This example runs 50 steps and saves plots in a timestamped directory. For other experiments, see the [PyTorch example](examples/02_simple_ml_integration.py), [scenario files](examples/configs) and [Makefile](Makefile).

</details>

## License

This project is licensed under the MIT License.
