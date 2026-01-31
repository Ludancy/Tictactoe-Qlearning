import pickle
import random

class QLearningAgent:
    def __init__(self, alpha=0.1, gamma=0.9, epsilon=1.0, epsilon_decay=0.9995, min_epsilon=0.01):
        self.q_table = {}
        self.alpha = alpha  # Learning rate
        self.gamma = gamma  # Discount factor
        self.epsilon = epsilon  # Exploration rate
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon

    def get_q_value(self, state, action):
        return self.q_table.get((state, action), 0.0)

    def choose_action(self, state, available_actions):
        if random.random() < self.epsilon:
            return random.choice(available_actions)
        
        q_values = [self.get_q_value(state, action) for action in available_actions]
        max_q = max(q_values)
        # Handle ties randomly to strictly avoid predictable deterministic behavior in early stages
        best_actions = [action for action, q in zip(available_actions, q_values) if q == max_q]
        return random.choice(best_actions)

    def learn(self, state, action, reward, next_state, next_available_actions):
        old_value = self.get_q_value(state, action)
        
        if next_available_actions:
            next_max = max([self.get_q_value(next_state, a) for a in next_available_actions])
        else:
            next_max = 0
            
        new_value = old_value + self.alpha * (reward + self.gamma * next_max - old_value)
        self.q_table[(state, action)] = new_value

    def decay_epsilon(self):
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

    def save_q_table(self, filename):
        with open(filename, 'wb') as f:
            pickle.dump(self.q_table, f)

    def load_q_table(self, filename):
        try:
            with open(filename, 'rb') as f:
                self.q_table = pickle.load(f)
            # When loading a trained model, usually we want low epsilon
            self.epsilon = self.min_epsilon 
        except FileNotFoundError:
            print("Q-table file not found, starting fresh.")
