"""Run the fixed-bonus experiment with the original CMLEGT simulator."""

import json
import sys
from pathlib import Path

import numpy as np

from mechanisms.cost import ComputationalCost
from mechanisms.reward import FixedReward
from simulation.simulator import EGTSimulator

ROOT = Path(__file__).resolve().parents[1]
SCENARIO = ROOT / "examples/configs/ch5_s4_free_rider_problem_config.json"
ROUNDS = 40
TRIALS = 100
BONUSES = range(17)


def load_scenario():
    """Keep the payoffs in the explanation in sync with the original scenario."""
    scenario = json.loads(SCENARIO.read_text(encoding="utf-8"))
    reward = scenario["reward_config"]
    cost = scenario["cost_config"]
    if not (
        scenario["reward_mechanism"] == "fixed"
        and scenario["cost_mechanism"] == "computational"
        and scenario["punishment_mechanism"] == "none"
        and reward["use_flat"]
        and reward["flat_reward"] == 10
        and cost["base_costs"] == {"honest": 15, "withholding": 7, "adversarial": 3}
        and cost["scaling_factor"] == 0
        and scenario["num_clients"] == 100
        and scenario["initial_distribution"] == [0.33, 0.33, 0.34]
    ):
        raise ValueError(
            "Scenario changed. Recheck the payoffs and starting mix in Payoff."
        )
    return scenario


def simulate(scenario, bonus, seed):
    # The simulator uses NumPy's global random stream. Reset it for each paired run.
    np.random.seed(seed)
    sim = EGTSimulator(
        num_clients=scenario["num_clients"],
        initial_distribution=np.array(scenario["initial_distribution"], dtype=float),
        config=scenario["simulator_config"],
    )
    base = scenario["reward_config"]["flat_reward"]
    reward = FixedReward(
        "fixed",
        {
            **scenario["reward_config"],
            "use_flat": False,
            "strategy_rewards": [base + bonus, base, base],
        },
    )
    cost = ComputationalCost("computational", scenario["cost_config"])
    for _ in range(ROUNDS):
        sim.update(reward, cost)
    return sim.get_history()["strategy_distribution"]


def sweep():
    scenario = load_scenario()
    curves = []
    for bonus in BONUSES:
        paths = np.asarray([simulate(scenario, bonus, seed) for seed in range(TRIALS)])
        if (
            paths.shape != (TRIALS, ROUNDS + 1, 3)
            or not np.isfinite(paths).all()
            or (paths < 0).any()
        ):
            raise ValueError(f"Invalid strategy probabilities for bonus {bonus}")
        np.testing.assert_allclose(paths.sum(axis=2), 1)
        # Compute means before encoding individual full-effort paths in basis points.
        curves.append(
            {
                "bonus": bonus,
                "paths": np.rint(paths[:, :, 0] * 10000).astype(int).tolist(),
                "mean": np.round(paths.mean(axis=0) * 100, 5).tolist(),
            }
        )
    return curves


if __name__ == "__main__":
    json.dump(sweep(), sys.stdout, separators=(",", ":"))
