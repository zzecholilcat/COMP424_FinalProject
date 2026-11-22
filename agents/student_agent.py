"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time
import random

def position_status(board, reserves, to_move, ply):
    # returns (winner, moves) where winner is 0 if draw, 1 or 2 if player 1 or 2 won, 
    # and moves is a list of valid moves for the player to move.
    last_mover = 3 - to_move
    winner = check_winner(board, last_mover)
    if winner != 0:
        return winner, []

    if ply >= MAX_PLIES:
        return 0, []

    moves = get_valid_moves(board, reserves, to_move)

    # By rule, if there are no valid moves, the last player to move wins.
    if not moves:
        return last_mover, []

    return None, moves

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self.rng = random.Random()        # random number generator
        self.turns = 0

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

        ply = 2 * self.turns + player - 1
        self.turns += 1

        winner, moves = position_status(board, reserves, player, ply)
        return self.rng.choice(moves)
