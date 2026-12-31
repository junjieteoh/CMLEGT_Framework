"""Run the standalone three-strategy example with NumPy and Matplotlib."""

import matplotlib.pyplot as plt
import numpy as np

# Preserve the original package exports without importing the ML stack for this script.
if __package__:
    from .registry.experiment import ExperimentBuilder
    from .visualization.visualizer import EGTVisualizer
    from .ml.integration import MLIntegration
    from .ml.pytorch import PyTorchIntegration, PyTorchTrainer
    from .registry.registry import MechanismRegistry
    from .core.mechanisms import RewardMechanism, CostMechanism, PunishmentMechanism


def run_example():
    """Plot 100 steps of replicator dynamics for a fixed payoff matrix."""
    print("Running EGT Framework Example")
    print("-----------------------------")

    strategy_labels = ['Honest', 'Withholding', 'Adversarial']
    num_steps = 100

    distribution = np.array([0.33, 0.33, 0.34])

    payoff_matrix = np.array([
        [3, 1, 0],   # Honest vs others
        [4, 2, 0.5], # Withholding vs others
        [5, 1, 1]    # Adversarial vs others
    ])

    history = [distribution.copy()]

    for step in range(num_steps):
        payoffs = np.dot(payoff_matrix, distribution)
        avg_payoff = np.sum(distribution * payoffs)
        delta = distribution * (payoffs - avg_payoff)
        distribution += 0.1 * delta

        distribution = np.maximum(0, distribution)
        distribution /= np.sum(distribution)
        history.append(distribution.copy())

        if step % 10 == 0 or step == num_steps - 1:
            print(f"Step {step}: Honest={distribution[0]:.3f}, "
                  f"Withholding={distribution[1]:.3f}, "
                  f"Adversarial={distribution[2]:.3f}")

    plt.figure(figsize=(10, 6))

    history_array = np.array(history)
    for i, label in enumerate(strategy_labels):
        plt.plot(history_array[:, i], label=label)

    plt.xlabel('Simulation Step')
    plt.ylabel('Strategy Proportion')
    plt.title('Strategy Evolution in EGT Simulation')
    plt.legend()
    plt.grid(True, alpha=0.3)

    if plt.isinteractive():
        plt.show()
    else:
        plt.savefig('egt_simulation.png')
        print("Saved plot to egt_simulation.png")

    plt.close()

    final_dist = distribution
    dominant_idx = np.argmax(final_dist)
    dominant_strategy = strategy_labels[dominant_idx]

    print("\nFinal Results:")
    print(f"Dominant strategy: {dominant_strategy} ({final_dist[dominant_idx]:.3f})")

    return {
        'history': history,
        'final_distribution': {label: final_dist[i] for i, label in enumerate(strategy_labels)}
    }


if __name__ == "__main__":
    run_example()
