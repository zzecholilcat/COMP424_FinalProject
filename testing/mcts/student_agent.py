"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time
import random
import math


ROLLOUT_PLIES = 50
TIME_MARGIN = 0.15
EXPLORATION = 1.4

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

    # UCT
    def select_child(self, root_player):
        log_visits = math.log(self.visits)          # log n(s)
        best_child = self.children[0]
        best_score = -math.inf

        for child in self.children:
            mean = child.value_sum / child.visits   # Q(s, a) = sum(rewards after (s, a)) / n(s, a)

            # Score the move from the perspective of the player choosing it.
            if self.to_move == root_player:
                value = mean
            else:
                value = 1.0 - mean

            bonus = EXPLORATION * math.sqrt(log_visits / child.visits)      # c * sqrt(log n(s) / n(s, a))
            score = value + bonus

            if score > best_score:
                best_child = child
                best_score = score

        return best_child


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

        # save the fallback at the beginning as root.untried will be modified during the search
        fallback = self.rng.choice(root.untried)
        if len(root.untried) == 1:
            return fallback

        while time.perf_counter() < deadline:
            node = root
            path = [root]

            # Follow existing children until we find an untried move or reach a terminal position.
            while node.children and not node.untried:
                node = node.select_child(player)
                path.append(node)

            # Expand one move from the position we reached.
            if node.untried:
                # Randomly select an untried move to avoid biasing the search.
                move_index = self.rng.randrange(len(node.untried))
                move = node.untried.pop(move_index)

                next_board, next_reserves = copy_state(node.board, node.reserves)
                execute_move(next_board, next_reserves, node.to_move, move)
                child = Node(next_board, next_reserves, 3 - node.to_move, node.ply + 1, move)
                node.children.append(child)

                # If the next move is a winning move for the player, return it immediately.
                if node is root and child.winner == player:
                    return move

                node = child
                path.append(node)

            reward = self.rollout(node, player, deadline)
            
            # rollout reached the time limit, stop and return the best_move so far
            if reward is None:
                break

            # Record the result at every node on the search path.
            for visited in path:
                visited.visits += 1
                visited.value_sum += reward

        best_move = fallback
        best_visits = 0

        for child in root.children:
            if child.visits > best_visits:
                best_move = child.move
                best_visits = child.visits

        return best_move