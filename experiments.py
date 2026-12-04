import csv
import os
import torch
from pathlib import Path
from statistics import mean
from agent import DQNAgent
from config import C
from random_baseline import run_random_baseline
from setup.plots import plot_final_returns, plot_q_gaps, plot_experiment_learning_curves, plot_matched_seed_returns
from setup.evaluate import evaluate
from train import run_training

def main():
    seeds = [0, 1, 2, 3, 4]
    decay_lengths = [12_000, 24_000]
    output_dir = Path(__file__).resolve().parent / "experiment_runs"
    output_dir.mkdir(exist_ok=True)
    
    original_dir = Path.cwd()
    original_decay = C.EPS_DECAY_STEPS
    
    try:
        os.chdir(output_dir)
        baseline_csv = run_random_baseline(n_episodes=100)
        
        with open(baseline_csv, newline="", encoding="utf-8") as file:
            random_mean_return = mean(float(row["return"]) for row in csv.DictReader(file))
            
            for decay in decay_lengths:
                schedule_dir = output_dir / f"decay_{decay}"
                schedule_dir.mkdir(exist_ok=True)
                os.chdir(schedule_dir)
                C.EPS_DECAY_STEPS = decay
                results_by_algorithm = {}
                evaluation_rows = []
                
                for double in [False, True]:
                    algorithm = "Double DQN" if double else "DQN"
                    label = f"{algorithm}\n{decay:,}-step decay"
                    results_by_algorithm[label] = []
                    
                    for seed in seeds:
                        checkpoint = (Path(C.MODELS_DIR) / f"dqn_seed{seed}_double{double}.pth")
                        
                        if not checkpoint.exists():
                            print(f"Training {algorithm}, decay {decay:,}, seed {seed}")
                            run_training(seed=seed, double=double, verbose=False)
                            
                        agent = DQNAgent(input_dim=6, output_dim=3, double=double)
                        weights = torch.load(checkpoint, map_location="cpu")
                        agent.qnetwork_local.load_state_dict(weights)
                        results = evaluate(agent)
                        results_by_algorithm[label].append(results)
                        evaluation_rows.append({
                            "algorithm": algorithm,
                            "seed": seed,
                            "decay_steps": decay,
                            "mean_return": results["mean_return"],
                            "success_rate": results["success_rate"],
                            "mean_q_gap": results["mean_q_gap"]
                        })
                        
                with open("evaluation_results.csv", "w", newline="", encoding="utf-8") as file:
                    fieldnames = ["algorithm", "seed", "decay_steps", "mean_return", "success_rate", "mean_q_gap"]
                    writer = csv.DictWriter(file, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(evaluation_rows)
                        
                plot_final_returns(results_by_algorithm, random_mean_return, "final_returns.png")
                plot_q_gaps(results_by_algorithm, "q_gaps.png")
                
    finally:
            C.EPS_DECAY_STEPS = original_decay
            os.chdir(original_dir)
        
    plot_experiment_learning_curves(output_dir, decay_lengths, seeds)
    plot_matched_seed_returns(output_dir, decay_lengths)    
                
if __name__ == "__main__":
    main()
