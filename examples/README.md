# CMLEGT examples

Run these commands from the repository root with Python 3.11 in a virtual environment.

## Simulate 100 participants

```sh
python -m pip install numpy==1.26.4 matplotlib python-ternary
make test
make run-basic
```

For a smaller example, run `python main.py`. It plots 100 steps with a fixed payoff matrix and saves `egt_simulation.png` in a non-interactive session.

The [basic example](01_basic_egt_simulation.py) runs 50 rounds. Look in `basic_sim_results_<timestamp>/` for the plots. Open `strategy_evolution.png` to see how the share of each strategy changes.

To reproduce the separate 40-round [Payoff experiment](../README.md#run-it-yourself), run `python -m payoff.build`.

## Train a model

Install the [research dependencies](../requirements.txt) with `python -m pip install -r requirements.txt` before using these commands.

- `make run-ml` runs the [PyTorch example](02_simple_ml_integration.py) with 5,000 training images and 1,000 test images from MNIST.
- `make run-collab` runs the [collaborative example](03_collaborative_ml.py) with multiple participants.
- `make list-scenarios` lists the available scenarios. Run `make run-multi SCENARIO=ch5_s4_free_rider_problem_config` to try the [equal-reward scenario](configs/ch5_s4_free_rider_problem_config.json) from different starting conditions.

The training examples use `data/` for MNIST. The first two write timestamped folders in the repository root. The scenario runner writes to `examples/results/`.
