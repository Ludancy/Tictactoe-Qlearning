import pygame
import sys
import os
import json
from game import TicTacToe
from agent import QLearningAgent

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (200, 0, 0)
BLUE = (0, 0, 200)
GRAY = (200, 200, 200)

# Dimensions
WIDTH, HEIGHT = 1200, 600 # Expanded to 1200 to prevent ANY truncation
BOARD_SIZE = 600
LINE_WIDTH = 15
BOARD_ROWS = 3
BOARD_COLS = 3
SQUARE_SIZE = BOARD_SIZE // BOARD_COLS
CIRCLE_RADIUS = SQUARE_SIZE // 3
CIRCLE_WIDTH = 15
CROSS_WIDTH = 25
SPACE = SQUARE_SIZE // 4

class TicTacToeGUI:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Tic-Tac-Toe vs Q-Learning Agent")
        self.screen.fill(WHITE)
        
        # Initialize fonts
        self.font = pygame.font.SysFont('Arial', 40)
        self.small_font = pygame.font.SysFont('Arial', 22) # Slightly smaller for stats
        
        self.game = TicTacToe()
        
        # Stats
        self.stats = {
            'games': 0,
            'player_wins': 0,
            'agent_wins': 0,
            'draws': 0,
            'last_q_value': 0.0
        }
        
        # Load training stats
        self.training_stats = None
        if os.path.exists("training_stats.json"):
            try:
                with open("training_stats.json", "r") as f:
                    self.training_stats = json.load(f)
            except:
                print("Could not load training stats.")
        
        # Load agent
        self.agent = QLearningAgent(epsilon=0)
        if os.path.exists("tic_tac_toe_q_table_O.pkl"):
            self.agent.load_q_table("tic_tac_toe_q_table_O.pkl")
            print("Agent loaded.")
        else:
            print("Agent not found, playing randomly.")

        self.running = True
        
        # Active Learning State
        self.learning_mode = False
        self.agent_last_state = None
        self.agent_last_action = None
        
        # Button Dimensions
        self.btn_rect = pygame.Rect(BOARD_SIZE + 20, 260, 250, 50) # Moved up to 260 to fit all stats
        
        self.draw_lines()

    def draw_lines(self):
        # Horizontal
        pygame.draw.line(self.screen, BLACK, (0, SQUARE_SIZE), (BOARD_SIZE, SQUARE_SIZE), LINE_WIDTH)
        pygame.draw.line(self.screen, BLACK, (0, 2 * SQUARE_SIZE), (BOARD_SIZE, 2 * SQUARE_SIZE), LINE_WIDTH)
        # Vertical
        pygame.draw.line(self.screen, BLACK, (SQUARE_SIZE, 0), (SQUARE_SIZE, HEIGHT), LINE_WIDTH)
        pygame.draw.line(self.screen, BLACK, (2 * SQUARE_SIZE, 0), (2 * SQUARE_SIZE, HEIGHT), LINE_WIDTH)
        
        # Divider for stats
        pygame.draw.line(self.screen, BLACK, (BOARD_SIZE, 0), (BOARD_SIZE, HEIGHT), 5)

    def draw_stats(self):
        # Clear stats area
        pygame.draw.rect(self.screen, WHITE, (BOARD_SIZE + 5, 0, WIDTH - BOARD_SIZE - 5, HEIGHT))
        
        x_offset = BOARD_SIZE + 20
        y_offset = 20
        spacing = 30 # Reduced from 40 to fit all stats vertically
        
        title = self.small_font.render("ESTADÍSTICAS", True, BLACK)
        self.screen.blit(title, (x_offset, y_offset))
        
        games = self.small_font.render(f"Partidas: {self.stats['games']}", True, BLACK)
        self.screen.blit(games, (x_offset, y_offset + spacing))
        
        p_wins = self.small_font.render(f"Tus Victorias: {self.stats['player_wins']}", True, RED)
        self.screen.blit(p_wins, (x_offset, y_offset + spacing * 2))
        
        a_wins = self.small_font.render(f"Agente (Q): {self.stats['agent_wins']}", True, BLUE)
        self.screen.blit(a_wins, (x_offset, y_offset + spacing * 3))
        
        draws = self.small_font.render(f"Empates: {self.stats['draws']}", True, GRAY)
        self.screen.blit(draws, (x_offset, y_offset + spacing * 4))
        
        # Info Q-Learning
        y_q = y_offset + spacing * 6
        q_title = self.small_font.render("CEREBRO AGENTE", True, BLACK)
        self.screen.blit(q_title, (x_offset, y_q))
        
        q_val_text = f"Valor Q Última: {self.stats['last_q_value']:.2f}"
        q_val = self.small_font.render(q_val_text, True, BLUE)
        self.screen.blit(q_val, (x_offset, y_q + spacing))
        
        # Learning Mode Button
        btn_color = (0, 180, 0) if self.learning_mode else GRAY
        pygame.draw.rect(self.screen, btn_color, self.btn_rect)
        pygame.draw.rect(self.screen, BLACK, self.btn_rect, 3) # Border
        
        btn_text_str = "APRENDIZAJE: ON" if self.learning_mode else "APRENDIZAJE: OFF"
        btn_text = self.small_font.render(btn_text_str, True, WHITE if self.learning_mode else BLACK)
        text_rect = btn_text.get_rect(center=self.btn_rect.center)
        self.screen.blit(btn_text, text_rect)
        
        # Info text (Exploitation vs Learning explanation)
        if self.learning_mode:
            info_txt = "(Aprendiendo de ti)"
            color = (0, 100, 0)
        else:
            info_txt = "(Solo compitiendo)"
            color = RED
            
        info_surf = self.small_font.render(info_txt, True, color)
        self.screen.blit(info_surf, (x_offset, self.btn_rect.bottom + 10))
        
        # Stats Table
        if self.training_stats:
            # Ensure table starts BELOW the button and its info text
            # Button bottom is around 350. Info text is below that.
            y_table = self.btn_rect.bottom + 40 
            
            # Use smaller font for table headers/content to fit
            table_font = pygame.font.SysFont('Arial', 18)
            bold_font = pygame.font.SysFont('Arial', 18, bold=True)
            
            # Headers
            headers = ["Categoría", "Dato", "Valor"]
            pygame.draw.line(self.screen, BLACK, (x_offset, y_table), (WIDTH - 20, y_table), 2)
            
            # Mapping data
            # Config
            alpha = self.training_stats.get('alpha', 0.1)
            gamma = self.training_stats.get('gamma', 0.95)
            # eps_start = self.training_stats.get('epsilon_start', 1.0)
            # eps_end = self.training_stats.get('epsilon_end', 0.01)
            rewards = self.training_stats.get('rewards', "+10/-10/0")
            
            # Results
            if self.stats['games'] > 0:
                # Dynamic Session Stats
                win_rate = (self.stats['agent_wins'] / self.stats['games']) * 100
                loss_rate = (self.stats['player_wins'] / self.stats['games']) * 100 
                
                effect = f"{win_rate:.1f}% (Sesión)"
                robust = f"{loss_rate:.1f}% Derrotas (Sesión)"
            else:
                # Static Training Stats (Fallback)
                effect = self.training_stats.get('effectiveness', "N/A")
                robust = self.training_stats.get('robustness', "N/A")
                
            # Dynamic Knowledge & Experience
            know = len(self.agent.q_table)
            initial_episodes = self.training_stats.get('episodes', 0)
            total_episodes = initial_episodes + self.stats['games']
            
            rows = [
                ("CONFIG", "Exploración", "Eps-Greedy (1.0->0.01)"),
                ("", "Aprendizaje", f"{alpha} (Bajo/Estable)"),
                ("", "Visión", f"{gamma} (Largo Plazo)"),
                ("", "Recompensas", f"{rewards}"),
                ("RESULTADOS", "Efectividad", effect),
                ("", "Robustez", robust),
                ("", "Conocimiento", f"{know} Estados (Dinámico)"),
                ("", "Experiencia", f"{total_episodes} Episodios"),
            ]
            
            current_y = y_table + 30
            for cat, metric, val in rows:
                if cat:
                    cat_surf = bold_font.render(cat, True, BLACK)
                    self.screen.blit(cat_surf, (x_offset, current_y))
                
                met_surf = table_font.render(metric, True, BLACK)
                self.screen.blit(met_surf, (x_offset + 140, current_y)) # More space for category
                
                val_surf = table_font.render(val, True, BLUE)
                self.screen.blit(val_surf, (x_offset + 300, current_y)) # More space for metric
                
                current_y += 25

    def draw_figures(self):
        for row in range(BOARD_COLS):
            for col in range(BOARD_ROWS):
                # Map row/col to board index 0-8
                # Board index: row * 3 + col
                index = row * 3 + col
                if self.game.board[index] == 1: # X
                    # Draw X
                    start_asc = (col * SQUARE_SIZE + SPACE, row * SQUARE_SIZE + SQUARE_SIZE - SPACE)
                    end_asc = (col * SQUARE_SIZE + SQUARE_SIZE - SPACE, row * SQUARE_SIZE + SPACE)
                    pygame.draw.line(self.screen, RED, start_asc, end_asc, CROSS_WIDTH)
                    
                    start_desc = (col * SQUARE_SIZE + SPACE, row * SQUARE_SIZE + SPACE)
                    end_desc = (col * SQUARE_SIZE + SQUARE_SIZE - SPACE, row * SQUARE_SIZE + SQUARE_SIZE - SPACE)
                    pygame.draw.line(self.screen, RED, start_desc, end_desc, CROSS_WIDTH)
                
                elif self.game.board[index] == -1: # O
                    # Draw O
                    center = (int(col * SQUARE_SIZE + SQUARE_SIZE // 2), int(row * SQUARE_SIZE + SQUARE_SIZE // 2))
                    pygame.draw.circle(self.screen, BLUE, center, CIRCLE_RADIUS, CIRCLE_WIDTH)

    def display_message(self, message):
        text = self.font.render(message, True, BLACK, WHITE)
        text_rect = text.get_rect(center=(BOARD_SIZE // 2, HEIGHT // 2))
        self.screen.blit(text, text_rect)
        pygame.display.update()
        pygame.time.wait(1500)

    def restart(self):
        self.game.reset()
        self.screen.fill(WHITE)
        self.draw_lines()
        self.draw_stats()

    def run(self):
        self.draw_stats()
        while self.running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    # Save on exit if we learned anything
                    if self.learning_mode:
                        self.agent.save_q_table("tic_tac_toe_q_table_O.pkl")
                        print("Saved Q-Table on exit.")
                    self.running = False
                    sys.exit()

                if event.type == pygame.MOUSEBUTTONDOWN and not self.game.game_over:
                    mouseX = event.pos[0] # x
                    mouseY = event.pos[1] # y
                    
                    # Check sidebar button
                    if mouseX > BOARD_SIZE:
                        if self.btn_rect.collidepoint(mouseX, mouseY):
                            self.learning_mode = not self.learning_mode
                            print(f"Learning Mode: {self.learning_mode}")
                            self.draw_stats()
                        continue

                    clicked_row = mouseY // SQUARE_SIZE
                    clicked_col = mouseX // SQUARE_SIZE

                    index = clicked_row * 3 + clicked_col
                    
                    if 0 <= index <= 8:
                        if self.game.make_move(index):
                            self.draw_figures()
                            pygame.display.update()
                            
                            if self.game.game_over:
                                self.handle_game_over()
                            else:
                                # Agent turn
                                self.agent_move()

            pygame.display.update()

    def agent_move(self):
        pygame.time.wait(500) # Small delay for realism
        state = self.game.get_state()
        available = self.game.available_actions()
        action = self.agent.choose_action(state, available)
        
        # Active Learning: Learn from previous state -> current state (Reward 0 for survival)
        if self.learning_mode and self.agent_last_state is not None:
             # We learn that the previous move didn't kill us immediately?
             # Actually, in Tic-Tac-Toe, we only learn when the opponent moves.
             # But here, we are making a move. The opponent (Human) just moved.
             # So we should update based on:
             # Last Agent State -> Last Agent Action -> (Human Move) -> Current State
             # Reward is 0 (ongoing)
             self.agent.learn(self.agent_last_state, self.agent_last_action, 0, state, available)

        # Update last state/action
        self.agent_last_state = state
        self.agent_last_action = action
        
        # Get Q-value for stats
        q_val = self.agent.get_q_value(state, action)
        self.stats['last_q_value'] = q_val
        self.draw_stats()
        
        self.game.make_move(action)
        self.draw_figures()
        pygame.display.update()
        
        if self.game.game_over:
            self.handle_game_over()

    def handle_game_over(self):
        self.stats['games'] += 1
        reward = 0
        
        if self.game.winner == 1:
            self.stats['player_wins'] += 1
            self.display_message("¡GANASTE!")
            reward = -10 # Agent lost
        elif self.game.winner == -1:
            self.stats['agent_wins'] += 1
            self.display_message("¡AGENTE GANA!")
            reward = 10 # Agent won
        else:
            self.stats['draws'] += 1
            self.display_message("¡EMPATE!")
            reward = 0 # Draw
        
        # Active Learning: Final Update
        if self.learning_mode and self.agent_last_state is not None:
            # Terminal state has no next actions
            self.agent.learn(self.agent_last_state, self.agent_last_action, reward, None, [])
            self.agent.save_q_table("tic_tac_toe_q_table_O.pkl") # Auto-save
        
        self.agent_last_state = None
        self.agent_last_action = None
        
        self.restart()

if __name__ == "__main__":
    gui = TicTacToeGUI()
    gui.run()
