"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, LINES)
from constants import *
import numpy as np
import time


WIN_SCORE = 10000  # score for winning

class SearchTimeout(Exception):
    """Stop the search when time is running out."""

# Weights by number of pieces in a line (0, 1, 2, 3, 4)
LINE_WEIGHTS = (0, 1, 10, 100, 0) # 4 is not possible in a non-winning line, so weight is 0
COVER_THREAT_BONUS = 50

def evaluate_board(board, reserves, player, opponent):
    """Evaluate the board state for the given player."""
    score = 0

    # Get the owner of each top piece(ignore piece sizes)
    owners, sizes = top_view(board)

    for line in LINES[WIN_LENGTH]:
        line_owners = [owners[x][y] for x, y in line]

        if OBSTACLE in line_owners:
            continue  # Skip lines with obstacles, cannot be completed

        player_count = line_owners.count(player)
        opponent_count = line_owners.count(opponent)

        # Calculate size bonus for the line
        size_bouns = 0
        for r,c in line:
            if sizes[r][c] == LARGE:
                size_bouns += 2
            elif sizes[r][c] == MEDIUM:
                size_bouns += 1

        # Update score based on the counts of pices and the size bonus
        if player_count > 0 and opponent_count == 0:
            score += LINE_WEIGHTS[player_count] + size_bouns
        elif opponent_count > 0 and player_count == 0:
            score -= LINE_WEIGHTS[opponent_count] + size_bouns

        elif COVER_THREAT_BONUS:
        # find a line with one opposing piece blocking it
            if player_count == WIN_LENGTH - 1 and opponent_count == 1:
                attacker = player
                blocker = opponent
                bonus = COVER_THREAT_BONUS
            elif opponent_count == WIN_LENGTH - 1 and player_count == 1:
                attacker = opponent
                blocker = player
                bonus = -COVER_THREAT_BONUS
            else:
                continue

            # Find the blocking piece and check its size.
            blocker_index = line_owners.index(blocker)
            row, col = line[blocker_index]
            blocking_size = sizes[row, col]

            # Check the attacker's reserve for a strictly larger piece.
            for size in range(blocking_size + 1, reserves.shape[1]):
                if reserves[attacker, size] > 0:
                    score += bonus
                    break

    return score


def minimax(board, reserves, turn, player, opponent, depth, moves_played, deadline, alpha, beta):
    """Minimax search algorithm with depth limit and time limit."""
    if time.perf_counter() >= deadline:
        raise SearchTimeout()

    game_over, winner, _ = check_endgame(board, reserves, turn, moves_played)

    # If the game is over, return the score based on the winner.
    if game_over:
        if winner == player:
            return WIN_SCORE
        elif winner == opponent:
            return -WIN_SCORE
        else:
            return 0  # draw

    # If the depth limit is reached, return an evaluation
    if depth == 0:
        return evaluate_board(board, reserves, player, opponent)

    legal_moves = get_valid_moves(board, reserves, turn)
    next_turn = opponent if turn == player else player

    if turn == player:
        best_score = float("-inf")
    else:
        best_score = float("inf")

    for move in legal_moves:
        if time.perf_counter() >= deadline:
            raise SearchTimeout()

        # Make a copy and simulate the move
        next_board, next_reserves = copy_state(board, reserves)
        execute_move(next_board, next_reserves, turn, move)

        # Recursively call minimax for the next turn
        score = minimax(next_board, next_reserves, next_turn, player, opponent, depth - 1, moves_played + 1, deadline, alpha, beta)

        # Update best score and alpha-beta values
        if turn == player:
            best_score = max(best_score, score)
            alpha = max(alpha, best_score)
        else:
            best_score = min(best_score, score)
            beta = min(beta, best_score)

        if alpha >= beta:
            break  # Alpha-beta pruning

    return best_score


@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self.moves_played = 0

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        start = time.perf_counter()
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.
        
        deadline = start + STEP_TIME_LIMIT - 0.15 # small margin to avoid timeout

        if player == 1: 
            move_played = 2 * self.moves_played
        else:
            move_played = 2 * self.moves_played + 1 

        self.moves_played += 1

        legal_moves = get_valid_moves(board, reserves, player)
        
        best_move = legal_moves[0]

        # iterative deepening
        max_depth = MAX_PLIES - move_played

        for depth in range(1, max_depth + 1):
            best_score_at_depth = float("-inf")
            best_move_at_depth = best_move

            try:
                for move in legal_moves:
                    if time.perf_counter() >= deadline:
                        raise SearchTimeout()
                    
                    # Make a copy and simulate the move
                    next_board, next_reserves = copy_state(board, reserves)
                    execute_move(next_board, next_reserves, player, move)

                    # Call minimax to evaluate the move
                    score = minimax(next_board, next_reserves, opponent, player, opponent, depth - 1, move_played + 1, deadline, best_score_at_depth, float("inf"))

                    # Update best move if this move has a better score
                    if score > best_score_at_depth:
                        best_score_at_depth = score
                        best_move_at_depth = move   

            except SearchTimeout:
                break  # Stop searching if time is up

            best_move = best_move_at_depth  # Update the best move found at this depth
            
            if best_score_at_depth == WIN_SCORE:
                break  # stop deepening if a winning move is found

            # Try the best move first at the next depth to improve pruning.
            if legal_moves[0] != best_move:
                legal_moves.remove(best_move)
                legal_moves.insert(0, best_move)

        return best_move
