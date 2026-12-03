import csv
import matplotlib.pyplot as plt

def plot_learning_curve(csv_file, output_file):
    episodes = []
    rewards = []

    # Read the CSV file
    with open(csv_file, 'r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        next(reader)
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
        mean_return = sum(run['mean_return'] for run in runs) / len(runs)
        plt.bar(algorithm, mean_return, label=algorithm)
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
        mean_q_gap = sum(run['mean_q_gap'] for run in runs) / len(runs)
        plt.bar(algorithm, mean_q_gap, label=algorithm)
    plt.xlabel('Algorithm')
    plt.ylabel('Mean Q Gap')
    plt.title('Mean Q Gaps by Algorithm')
    plt.legend()
    plt.savefig(output_file)
    plt.close()
    
    
if __name__ == "__main__":
    plot_learning_curve('learning_curve.csv', 'learning_curve.png')