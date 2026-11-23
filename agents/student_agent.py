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
    def __init__(self, board, reserves, to_move, ply, move=None):
        self.board = board
        self.reserves = reserves
        self.to_move = to_move
        self.ply = ply

        # The move from the parent position to this position.
        self.move = move

        self.winner, self.untried = position_status(board, reserves, to_move, ply)

        # Store expanded positions and completed rollout results.
        self.children = []
        self.visits = 0
        self.value_sum = 0.0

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

        ply = 2 * self.turns + player - 1
        self.turns += 1

        root = Node(board, reserves, player, ply)
        
        self.rng.shuffle(root.untried)
        fallback = root.untried[-1]
        if len(root.untried) == 1:
            return fallback

        index = 0

        while time.perf_counter() < deadline:
            if root.untried:
                # Expand one move and save the resulting position.
                move = root.untried.pop()
                next_board, next_reserves = copy_state(root.board, root.reserves)
                execute_move(next_board, next_reserves, root.to_move, move)
                child = Node(next_board, next_reserves, opponent, root.ply + 1, move)
                root.children.append(child)

                if child.winner == player:
                    return move
            
            else:
                # Reuse the saved children in round-robin order.
                child = root.children[index]
                index = (index + 1) % len(root.children)

            reward = self.rollout(child, player, deadline)
            
            if reward is None:
                break

            child.visits += 1
            child.value_sum += reward

        best_move = fallback
        best_average = -1.0

        for child in root.children:
            if child.visits == 0:
                continue

            average = child.value_sum / child.visits
            if average > best_average:
                best_move = child.move
                best_average = average

        return best_move