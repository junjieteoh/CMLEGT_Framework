# CMLEGT

I built this simulator for my final year project at the National University of Singapore. I wanted to know what would make teams pay the cost of training a model when they could use it for free.

CMLEGT stands for *Collaborative Machine Learning with Evolutionary Game Theory*.

## Payoff

In this follow-up simulation, 100 teams choose between full effort, partial effort and a low-quality update. Strategies that earn more after costs tend to spread.

[![After 40 rounds the average share choosing full effort is 3% at 6 points, 49% at 7 points and 96% at 8 points. The low-quality update pays 7 points.](payoff/comparison.svg)](payoff/index.html)

A low-quality update earns 7 points. When full effort pays the same, its average share after 40 rounds is **49%**. One extra point raises it to **96%**. Each figure averages 100 runs.

Payoff assumes the system can identify full effort perfectly and pay the bonus. It simulates choices without training a model.

**[Download the demo](payoff/index.html)** using GitHub’s **Download raw file** button. Open the saved HTML file in a browser to change the bonus, replay the rounds or export the data. It works offline.

<details>
<summary>Why does a tie give 49%?</summary>

The starting mix is 33% full effort, 33% partial effort and 34% low-quality updates. Partial effort earns only 3 points. As it declines, the two strategies earning 7 split the group almost evenly on average.

The full-effort share at round 40 ranged from 23% to 75% across the 100 runs with equal pay. Choose **Try your own reward** in the demo to see the individual runs.

</details>

## The dissertation

*Incentivizing Collaboration in Machine Learning Agents*

Teoh Jun Jie · BComp dissertation, CP4101 · NUS School of Computing · 2024/25

Chapter 5 studies a model that recognises handwritten digits. With [equal rewards](examples/configs/ch5_s4_free_rider_problem_config.json), teams could save computing time by letting others train the model. [Rewarding useful contributions](examples/configs/ch5_s4_reward_shapley_config.json) encouraged cooperation. Adding [penalties based on past behaviour](examples/configs/ch5_s4_combined_config.json) helped cooperation spread faster in the scenarios studied.

## Run it yourself

Rebuild the demo and chart with Python 3.11.

```sh
git clone https://github.com/junjieteoh/CMLEGT_Framework.git
cd CMLEGT_Framework
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==1.26.4
python -m payoff.build
```

The [experiment](payoff/sweep.py) tests 17 bonuses from 0 to 16 with the same 100 seeds. Each team earns 10 points before costs. Full effort costs 15, partial effort costs 7 and a low-quality update costs 3. Only full effort receives the bonus. The [builder](payoff/build.py) writes `payoff/index.html` and `payoff/comparison.svg`.

The [examples](examples/README.md) include a 50-round simulation and PyTorch training runs. The [simulator](simulation/simulator.py) tracks three strategies called honest, withholding and adversarial. Their payoffs depend on the [reward](mechanisms/reward.py), [cost](mechanisms/cost.py) and [penalty](mechanisms/punishment.py) rules.

## License

MIT
