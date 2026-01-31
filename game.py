import random

class TicTacToe:
    def __init__(self):
        self.board = [0] * 9
        self.winner = None
        self.game_over = False
        self.current_player = 1  # 1 for X, -1 for O

    def reset(self):
        self.board = [0] * 9
        self.winner = None
        self.game_over = False
        self.current_player = 1
        return self.get_state()

    def get_state(self):
        return str(self.board)

    def available_actions(self):
        return [i for i, x in enumerate(self.board) if x == 0]

    def make_move(self, action):
        if self.board[action] != 0 or self.game_over:
            return False

        self.board[action] = self.current_player
        
        # Check for winner
        result = self.check_winner()
        if result is not None:
            self.game_over = True
            self.winner = result
        else:
            # Check for draw
            if 0 not in self.board:
                self.game_over = True
                self.winner = 0
            else:
                self.current_player *= -1
        
        return True

    def check_winner(self):
        # Rows
        for i in range(0, 9, 3):
            row = self.board[i:i+3]
            if abs(sum(row)) == 3:
                return row[0]
        
        # Columns
        for i in range(3):
            col = self.board[i::3]
            if abs(sum(col)) == 3:
                return col[0]
        
        # Diagonals
        d1 = [self.board[0], self.board[4], self.board[8]]
        if abs(sum(d1)) == 3:
            return d1[0]
        
        d2 = [self.board[2], self.board[4], self.board[6]]
        if abs(sum(d2)) == 3:
            return d2[0]
            
        return None

    def print_board(self):
        symbols = {0: ' ', 1: 'X', -1: 'O'}
        print(f" {symbols[self.board[0]]} | {symbols[self.board[1]]} | {symbols[self.board[2]]} ")
        print("---+---+---")
        print(f" {symbols[self.board[3]]} | {symbols[self.board[4]]} | {symbols[self.board[5]]} ")
        print("---+---+---")
        print(f" {symbols[self.board[6]]} | {symbols[self.board[7]]} | {symbols[self.board[8]]} ")
