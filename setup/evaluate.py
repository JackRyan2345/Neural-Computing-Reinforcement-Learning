import gymnasium as gym
import torch
from agent import DQNAgent
from config import C

def evaluate(agent, episodes=100, seed=10_000):
    env = gym.make(C.ENV_ID)
    scores = []
    q_gaps = []
    goals_reached = 0
    
    try:
        for episode in range(episodes):
            state, _ = env.reset(seed=seed + episode)
            
            state_tensor = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                predicted_q = agent.qnetwork_local(state_tensor).max(1)[0].item()
                score = 0.0
                discounted_return = 0.0
                discount_factor = 1.0
                terminated = truncated = False
                
                while not (terminated or truncated):
                    action = agent.act(state, eps=0.0)
                    state, reward, terminated, truncated, _ = env.step(action)
                    score += reward
                    discounted_return += reward * discount_factor
                    discount_factor *= agent.gamma
                
            scores.append(score)
            goals_reached += int(terminated)
            q_gaps.append(predicted_q - discounted_return)
            
    finally:
        env.close()
        
    return {
        "mean_return": sum(scores) / episodes,
        "success_rate": goals_reached / episodes,
        "episode_returns": scores,
        "mean_q_gap": sum(q_gaps) / episodes,
    }
    
if __name__ == "__main__":
    agent = DQNAgent(input_dim=6, output_dim=3)
    results = evaluate(agent, episodes=3)
    
    print(f"Mean Return: {results['mean_return']:.2f}")
    print(f"Success Rate: {results['success_rate']:.1%}")