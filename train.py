from game import TicTacToe
from agent import QLearningAgent
import time
import random
import json

def train():
    try:
        episodes_input = input("Ingrese número de episodios de entrenamiento (Default 200000): ")
        episodes = int(episodes_input) if episodes_input.strip() else 200000
    except ValueError:
        episodes = 200000
        print("Entrada inválida, usando 200000.")

    print(f"Iniciando entrenamiento por {episodes} episodios...")
    
    env = TicTacToe()
    # Agent 1 (X)
    # Using Gamma 0.95 to match user theory request
    agent1 = QLearningAgent(alpha=0.1, gamma=0.95, epsilon=1.0, epsilon_decay=0.99995, min_epsilon=0.01)
    # Agent 2 (O)
    agent2 = QLearningAgent(alpha=0.1, gamma=0.95, epsilon=1.0, epsilon_decay=0.99995, min_epsilon=0.01)
    
    agents = {1: agent1, -1: agent2}
    
    start_time = time.time()
    
    # Stats tracking
    phase1_wins = 0
    phase1_total = 0
    phase2_losses = 0
    phase2_total = 0
    
    wins = 0
    losses = 0
    draws = 0
    
    print(f"{'Episodio':<10} | {'Epsilon':<8} | {'Win Rate':<10} | {'Loss Rate':<10} | {'Draw Rate':<10}")
    print("-" * 60)

    for episode in range(episodes):
        state = env.reset()
        done = False
        
        # Phase 1: Exploration/Random Opponent (First 50%)
        is_phase_1 = episode < episodes // 2
        
        if is_phase_1:
            agent2.epsilon = 1.0 
        
        history = {1: None, -1: None}
        
        while not done:
            current_player = env.current_player
            agent = agents[current_player]
            available_actions = env.available_actions()
            
            # Delayed Update
            if history[current_player] is not None:
                prev_state, prev_action = history[current_player]
                agent.learn(prev_state, prev_action, 0, state, available_actions)
            
            # Action
            action = agent.choose_action(state, available_actions)
            history[current_player] = (state, action)
            
            # Move
            env.make_move(action)
            new_state = env.get_state()
            
            if env.game_over:
                if env.winner == 0: # Draw
                    agent.learn(state, action, 0, new_state, [])
                    draws += 1
                    if is_phase_1: phase1_total += 1
                    else: phase2_total += 1
                    
                    opp_player = -1 * current_player
                    if history[opp_player]:
                        agents[opp_player].learn(history[opp_player][0], history[opp_player][1], 0, new_state, [])
                        
                else: # Winner
                    if env.winner == 1: # Agent 1 Won
                        wins += 1
                        if is_phase_1: 
                            phase1_wins += 1
                            phase1_total += 1
                        else:
                            phase2_total += 1
                            
                        agent.learn(state, action, 10, new_state, [])
                        if history[-1]:
                            agents[-1].learn(history[-1][0], history[-1][1], -10, new_state, [])
                    else: # Agent 1 Lost (Agent 2 Won)
                        losses += 1
                        if is_phase_1:
                            phase1_total += 1
                        else:
                            phase2_losses += 1
                            phase2_total += 1
                            
                        agent.learn(state, action, -10, new_state, []) 
                        agents[-1].learn(state, action, 10, new_state, [])
                        if history[1]:
                             agents[1].learn(history[1][0], history[1][1], -10, new_state, [])
                
                done = True
            
            state = new_state

        # Decay
        agent1.decay_epsilon()
        if not is_phase_1:
            agent2.decay_epsilon()
        
        # Stats Report every 5000 episodes
        if (episode + 1) % 5000 == 0:
            total = wins + losses + draws
            if total > 0:
                print(f"{episode + 1:<10} | {agent1.epsilon:<.4f}   | {wins/total:<.1%}     | {losses/total:<.1%}      | {draws/total:<.1%}")
            
            # Reset interval counters
            if (episode + 1) < episodes:
                wins = 0
                losses = 0
                draws = 0

    print(f"Training completed in {time.time() - start_time:.2f} seconds.")
    
    agent1.save_q_table("tic_tac_toe_q_table_X.pkl")
    agent2.save_q_table("tic_tac_toe_q_table_O.pkl")
    print("Q-tables saved.")
    
    # Calculate detailed stats
    effectiveness = (phase1_wins / phase1_total * 100) if phase1_total > 0 else 0
    robustness = (phase2_losses / phase2_total * 100) if phase2_total > 0 else 0
    knowledge = len(agent1.q_table)
    
    stats = {
        "alpha": agent1.alpha,
        "gamma": agent1.gamma,
        "epsilon_start": 1.0,
        "epsilon_end": agent1.epsilon,
        "rewards": "+10 / -10 / 0",
        "effectiveness": f"{effectiveness:.1f}%",
        "robustness": f"{robustness:.1f}%", # Should be close to 0 losses
        "knowledge": knowledge,
        "episodes": episodes
    }
    
    with open("training_stats.json", "w") as f:
        json.dump(stats, f)
    print("Detailed statistics saved to training_stats.json")

if __name__ == "__main__":
    train()
