import csv
import matplotlib.pyplot as plt
import pandas as pd

def plot_learning_curve(csv_file, output_file):
    episodes = []
    rewards = []

    # Read the CSV file
    with open(csv_file, 'r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            episodes.append(int(row['episode']))
            rewards.append(float(row['return']))

    # Plotting
    plt.figure(figsize=(10, 5))
    plt.plot(episodes, rewards, label='Episode Reward', color='blue')
    plt.xlabel('Episodes')
    plt.ylabel('Reward')
    plt.title('Learning Curve')
    plt.legend()
    plt.grid()
    plt.savefig(output_file)
    plt.close()
    
    
def plot_final_returns(results_by_algorithm, random_mean_return, output_file):
    plt.figure(figsize=(7,4))
    for algorithm, runs in results_by_algorithm.items():
        values = [run['mean_return'] for run in runs]
        mean_return = sum(values) / len(values)
        plt.bar(algorithm, mean_return)
        plt.scatter([algorithm] * len(values), values, color='black', zorder=3)

    plt.axhline(y=random_mean_return, color='red', linestyle='--', label='Random Agent')
    plt.xlabel('Algorithm')
    plt.ylabel('Mean Return')
    plt.title('Final Returns by Algorithm')
    plt.legend()
    plt.savefig(output_file)
    plt.close()
    
def plot_q_gaps(results_by_algorithm, output_file):
    plt.figure(figsize=(7,4))
    for algorithm, runs in results_by_algorithm.items():
        values = [run['mean_q_gap'] for run in runs]
        plt.bar(algorithm, sum(values) / len(values))
        plt.scatter([algorithm] * len(values), values, color='black', zorder=3)
    plt.axhline(0, color='grey', linestyle='--')
    plt.ylim(-8,8)
    plt.xlabel('Algorithm')
    plt.ylabel('Mean Q Gap')
    plt.title('Mean Q Gaps by Algorithm')
    plt.savefig(output_file)
    plt.close()
    
    
def plot_experiment_learning_curves(root, decays, seeds):
    fig, axes = plt.subplots( 1, len(decays), figsize=(6 * len(decays), 4), sharey=True, sharex=True, squeeze=False)
    for ax, decay in zip(axes[0], decays):
        log_dir = root / f"decay_{decay}" / "logs"
        
        for double, label, color in (False, "DQN", "blue"), (True, "Double DQN", "orange"):
            for seed in seeds:
                log_file = log_dir / f"training_seed{seed}_double{double}.csv"
                if log_file.exists():
                    df = pd.read_csv(log_file)
                    ax.plot(df['steps'], df['return'], label=f"{label} (seed {seed})", color=color, alpha=0.5)
                    
            ax.set_title(f"Decay {decay:,} steps")
            ax.set_xlabel("Total Environment Steps")
            ax.set_ylabel("Return")
            ax.grid()
        
    axes[0,0].set_ylabel("Return")
    axes[0,0].legend()
    fig.tight_layout()
    fig.savefig(root / "learning_curves.png")
    plt.close(fig)
        
def plot_matched_seed_returns(root, decays):
    fig, axes = plt.subplots(1, len(decays), figsize=(5 *len(decays), 4), sharey=True, sharex=True, squeeze=False)
    
    for ax, decay in zip(axes[0], decays):
        results = pd.read_csv(root / f"decay_{decay}" / "evaluation_results.csv")
        paired = results.pivot(index="seed", columns="algorithm", values="mean_return")

        for seed, row in paired.iterrows():
            ax.plot([0, 1], [row["DQN"], row["Double DQN"]],
                    marker="o", label=f"Seed {seed}")

        ax.set_xticks([0, 1], ["Vanilla DQN", "Double DQN"])
        ax.set_title(f"Decay {decay:,} steps")
        ax.grid(axis="y", alpha=0.25)

    axes[0, 0].set_ylabel("Mean evaluation return")
    axes[0, -1].legend()
    fig.tight_layout()
    fig.savefig(root / "paired_seed_returns.png")
    plt.close(fig)

if __name__ == "__main__":
    plot_learning_curve('learning_curve.csv', 'learning_curve.png')