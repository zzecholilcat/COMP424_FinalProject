"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time
import random


ROLLOUT_PLIES = 50
TIME_MARGIN = 0.2

# to_move is the player to move, ply is the number of plies played so far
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

class Node:
    def __init__(self, board, reserves, to_move, ply):
        self.board = board
        self.reserves = reserves
        self.to_move = to_move
        self.ply = ply

        # A winner of None means play continues.
        # Untried moves are legal moves we have yet to explore from this position.
        self.winner, self.untried = position_status(board, reserves, to_move, ply)



@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self.rng = random.Random()        # random number generator
        self.turns = 0

    def rollout(self, node, root_player, deadline):
        winner = node.winner

        if winner is None:
            # Play on a copy so the starting node can be reused.
            board, reserves = copy_state(node.board, node.reserves)
            to_move = node.to_move
            ply = node.ply
            moves = node.untried

            for _ in range(ROLLOUT_PLIES):
                if time.perf_counter() >= deadline:
                    return None

                move = self.rng.choice(moves)
                execute_move(board, reserves, to_move, move)

                to_move = 3 - to_move
                ply += 1
                winner, moves = position_status(board, reserves, to_move, ply)
                if winner is not None:
                    break

        # Return 0.5 for a draw, 1.0 for a win, and 0.0 for a loss.
        if winner is None or winner == 0:
            return 0.5
        return 1.0 if winner == root_player else 0.0

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        start = time.perf_counter()
        deadline = start + STEP_TIME_LIMIT - TIME_MARGIN
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.

        ply = 2 * self.turns + player - 1
        self.turns += 1

        root = Node(board, reserves, player, ply)
        
        moves = root.untried.copy()
        self.rng.shuffle(moves)
        fallback = moves[0]
        if len(moves) == 1:
            return fallback

        totals = {}     # move -> total reward
        counts = {}     # move -> number of times tried
        index = 0

        while time.perf_counter() < deadline:
            move = moves[index]

            # Start each trial from the same root position.
            next_board, next_reserves = copy_state(root.board, root.reserves)
            execute_move(next_board, next_reserves, root.to_move, move)
            child = Node(next_board, next_reserves, opponent, root.ply + 1)

            if child.winner == player:
                return move

            reward = self.rollout(child, player, deadline)
            
            # ran out of time during rollout
            if reward is None:
                break

            # Track the total reward and completed rollouts for each move.
            totals[move] = totals.get(move, 0.0) + reward
            counts[move] = counts.get(move, 0) + 1

            # Move to the next candidate, wrapping around after the last one.
            index = (index + 1) % len(moves)

        best_move = fallback
        best_average = -1.0

        for move, total in totals.items():
            average = total / counts[move]
            if average > best_average:
                best_move = move
                best_average = average

        return best_move
