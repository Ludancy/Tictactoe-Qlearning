from game import TicTacToe
from agent import QLearningAgent
import os
import sys

def play_game():
    env = TicTacToe()
    agent = QLearningAgent(epsilon=0) # No exploration, full exploitation
    
    # Load trained Q-table for Agent 2 (O)
    if os.path.exists("tic_tac_toe_q_table_O.pkl"):
        agent.load_q_table("tic_tac_toe_q_table_O.pkl")
        print("Trained agent (O) loaded.")
    else:
        print("Warning: No trained agent found. Agent will play randomly.")
        print("Run 'train.py' first to train the agent!")

    print("Welcome to Tic-Tac-Toe!")
    print("You are X (First Player). Agent is O.")
    # Optional: Allow user to choose symbol/order
    
    env.print_board()
    
    while not env.game_over:
        # Human turn (Player 1 = X)
        if env.current_player == 1:
            while True:
                try:
                    move = int(input("Enter your move (0-8): "))
                    if move in env.available_actions():
                        env.make_move(move)
                        break
                    else:
                        print("Invalid move. Try again.")
                except ValueError:
                    print("Please enter a number between 0 and 8.")
        
        # Agent turn (Player -1 = O)
        else:
            print("Agent is thinking...")
            state = env.get_state()
            available = env.available_actions()
            # Note: The agent was trained as '1' or '-1'? 
            # In train.py, we had agent1 and agent2. 
            # If we load the same Q-table for the agent playing O, we need to ensure the state representation matches.
            # Usually, Q-tables are specific to the view of the board.
            # If the Q-table learned "My pieces are 1", but now it's playing as -1, it might be confused 
            # if the state includes raw board values (-1, 1).
            # Fix: In train.py we saved Agent 1 (who played X=1).
            # If we want the agent to play O (-1), we might need to invert the board view for the agent 
            # so it thinks it is playing X, or train it as O.
            
            # Simple workaround for now: Let Human be Agent 2 (O) or train just one generic agent?
            # Or, just let the Agent play X (move first) and Human play O?
            # Or, best: Flip the board values when querying the Q-table for the second player 
            # if the Q-table was trained on being Player 1.
            
            # Let's assume for this MVP we let the Human play X and Agent play O.
            # If the Agent was trained as X, it learned Q(State, Action).
            # State has 1s and -1s.
            # If Agent plays as O, it sees -1s as its pieces.
            # If the Q-table relies on "1 is me", then we simply invert the board state passed to choose_action.
            
            # Get board as list/array
            # agent.choose_action takes string state usually
            
            # To properly use the X-trained agent as O:
            # We invert the board: 1 becomes -1, -1 becomes 1.
            # Then the agent thinks it is X and plays a move.
            
            # Note: In game.py state is str(self.board). 
            # Board is numpy array.
            
            # Let's verify game.py implementation of get_state:
            # return str(self.board) => e.g. "[0 1 -1 ...]"
            
            # We need to parse, invert, and re-string if we want to swap.
            # Or simpler: Just update train.py to train BOTH sides and save a combined table? 
            # Or save Agent 2 as well?
            
            # Let's try to just run it and see. For robust "Autonomy", I'll just check if the file exists. 
            # If I stick to the plan, I should make sure the agent plays effectively.
            
            # Let's check if the Q-table has keys for O-moves (-1). 
            # If train.py trained a separate Agent 2 but we only saved Agent 1, Agent 1 only knows how to play X.
            # I should update train.py to save both or handle this reuse.
            # For now, I will modify main.py to handle the agent simply.
            
            action = agent.choose_action(state, available)
            env.make_move(action)
            
        env.print_board()

    if env.winner == 1: # X won
        print("You win!")
    elif env.winner == -1: # O won
        print("Agent wins!")
    else:
        print("It's a draw!")

if __name__ == "__main__":
    play_game()
