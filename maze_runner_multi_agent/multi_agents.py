"""
multi_agents.py
---------------
THE MAZE RUNNER - Mini Project 2: Adversarial Search

This is where you write Thomas's agents (Questions 1-5).

An agent has a method getAction(gameState) that returns one of
gameState.getLegalActions(0): 'North', 'South', 'East', 'West' or 'Stop'.
Read the GameState methods in game.py before you start.

  * Thomas is agent 0. The Grievers are agents 1, 2, ..., n-1, where
    n = gameState.getNumAgents(). They move in that order.
  * ONE PLY is one move by every agent: Thomas, then each Griever. A search
    of depth 2 looks two plies ahead (Thomas, every Griever, Thomas, every
    Griever) and then calls self.evaluationFunction on the states it reaches.
  * Stop expanding at the depth limit OR when the game is over
    (state.isWin() or state.isLose()), and evaluate that state with
    self.evaluationFunction.
  * Generate successors with state.generateSuccessor(agentIndex, action),
    taking the actions in the order getLegalActions returns them.
  * If several actions at the root tie for the best value, return the FIRST
    of them.
"""

import random

import util
from game import Agent
from maze import STOP


# ----------------------------------------------------------------------
# Q0 (worked example, not graded): the beeline
# ----------------------------------------------------------------------
class BeelineAgent(Agent):
    """
    Not a real game-playing agent: Thomas runs straight for the nearest code
    piece (or for the exit once it is open) and ignores the Grievers
    completely. It shows you how to read a GameState and how to look one move
    ahead. Try it:
        python play.py -a beeline -l duel            (often escapes)
        python play.py -a beeline -l arena_medium    (runs into a Griever)
    """

    def getAction(self, gameState):
        pos = gameState.getRunnerPosition()
        targets = list(gameState.getKeys()) or [gameState.getExit()]
        best, bestDistance = STOP, float('inf')
        for action in gameState.getLegalActions(self.index):
            nextState = gameState.generateRunnerSuccessor(action)
            nextPos = nextState.getRunnerPosition()
            d = min(gameState.mazeDistance(nextPos, t) for t in targets)
            if d < bestDistance:
                best, bestDistance = action, d
        return best


# ----------------------------------------------------------------------
# Q1: Reflex agent
# ----------------------------------------------------------------------
class ReflexAgent(Agent):
    """
    A reflex agent looks at the moves available right now and picks the one
    that leads to the best-looking state, according to evaluationFunction.
    It does not look further ahead.

    getAction is written for you. Your job is evaluationFunction.
    """

    def getAction(self, gameState):
        legalMoves = gameState.getLegalActions()

        # Score every move and pick one of the best (ties broken at random).
        scores = [self.evaluationFunction(gameState, action) for action in legalMoves]
        bestScore = max(scores)
        bestIndices = [index for index in range(len(scores)) if scores[index] == bestScore]
        chosenIndex = random.choice(bestIndices)
        return legalMoves[chosenIndex]

    def evaluationFunction(self, currentGameState, action):
        successorGameState = currentGameState.generateRunnerSuccessor(action)
        newPos = successorGameState.getRunnerPosition()
        newKeys = successorGameState.getKeys()
        newGrieverPositions = successorGameState.getGrieverPositions()

        value = successorGameState.getScore()
        if successorGameState.isWin() or successorGameState.isLose():
            return value

        dist = successorGameState.mazeDistance

        # Length of the remaining route: nearest key, then next nearest, ..., then exit
        route, here, left = 0, newPos, set(newKeys)
        while left:
            nxt = min(left, key=lambda k: dist(here, k))
            route += dist(here, nxt)
            here = nxt
            left.remove(nxt)
        route += dist(here, successorGameState.getExit())
        value -= 2 * route

        # Penalise only the nearest Griever, and only when it is close
        if newGrieverPositions:
            nearest = min(dist(newPos, g) for g in newGrieverPositions)
            if nearest <= 1:
                value -= 200
            elif nearest == 2:
                value -= 40

        if action == 'Stop':
            value -= 5

        return value


def scoreEvaluationFunction(currentGameState):
    """
    The default evaluation function for the search agents: just the score.
    """
    return currentGameState.getScore()


class MultiAgentSearchAgent(Agent):
    """
    Common parent of MinimaxAgent, AlphaBetaAgent and ExpectimaxAgent.
    You do not need to change anything here, but you will use
    self.depth and self.evaluationFunction.

    Do NOT change this class.
    """

    def __init__(self, evalFn='scoreEvaluationFunction', depth='2'):
        Agent.__init__(self, 0)     # Thomas is always agent 0
        self.evaluationFunction = globals()[evalFn] if isinstance(evalFn, str) else evalFn
        self.depth = int(depth)


# ----------------------------------------------------------------------
# Q2: Minimax
# ----------------------------------------------------------------------
class MinimaxAgent(MultiAgentSearchAgent):
    """
    Q2: Thomas maximises, every Griever minimises.
    """

    def getAction(self, gameState):
        """
        Returns the minimax action from gameState, searching self.depth plies
        and evaluating the states at the bottom with self.evaluationFunction.

        Useful methods:
            gameState.getLegalActions(agentIndex)
            gameState.generateSuccessor(agentIndex, action)
            gameState.getNumAgents()
            gameState.isWin(), gameState.isLose()

        Hint: a recursive helper value(state, agentIndex, depth) is the most
        natural way to write this. Work out which agent moves next, and when
        the depth goes up.
        """
        "*** YOUR CODE HERE ***"
        bestAction = None
        bestValue = float('-inf')
        nextAgent, nextDepth = self.nextTurn(gameState, 0, 0)

        for action in gameState.getLegalActions(0):
            successor = gameState.generateRunnerSuccessor(action)
            value = self.value(successor, nextAgent, nextDepth)
            if value > bestValue:
                bestValue = value
                bestAction = action

        return bestAction

    def value(self, state, agentIndex, depth):
        if state.isOver() or (agentIndex == 0 and depth == self.depth):
            return self.evaluationFunction(state)
        if agentIndex == 0:
            return self.maxValue(state, depth)
        return self.minValue(state, agentIndex, depth)

    def maxValue(self, state, depth):
        v = float('-inf')
        nextAgent, nextDepth = self.nextTurn(state, 0, depth)
        for action in state.getLegalActions(0):
            successor = state.generateSuccessor(0, action)
            v = max(v, self.value(successor, nextAgent, nextDepth))
        return v

    def minValue(self, state, agentIndex, depth):
        v = float('inf')
        nextAgent, nextDepth = self.nextTurn(state, agentIndex, depth)
        for action in state.getLegalActions(agentIndex):
            successor = state.generateSuccessor(agentIndex, action)
            v = min(v, self.value(successor, nextAgent, nextDepth))
        return v

    def nextTurn(self, state, agentIndex, depth):
        nextAgent = (agentIndex + 1) % state.getNumAgents()
        if nextAgent == 0:
            depth += 1
        return nextAgent, depth


# ----------------------------------------------------------------------
# Q3: Alpha-beta pruning
# ----------------------------------------------------------------------
class AlphaBetaAgent(MultiAgentSearchAgent):
    """
    Q3: minimax with alpha-beta pruning.
    """

    def getAction(self, gameState):
        """
        Returns the same action as MinimaxAgent, but skips the parts of the
        tree that cannot change the decision.

        Do NOT prune on equality: prune only when a value is STRICTLY better
        than the bound (v > beta at Thomas's levels, v < alpha at a
        Griever's levels). Remember to update alpha at the root as well.
        """
        "*** YOUR CODE HERE ***"
        numAgents = gameState.getNumAgents()
        legalActions = gameState.getLegalActions(0)
        if not legalActions:
            return None

        def value(state, agentIndex, depth, alpha, beta):
            if depth == self.depth or state.isWin() or state.isLose():
                return self.evaluationFunction(state)
            if agentIndex == 0:
                return maxValue(state, depth, alpha, beta)
            return minValue(state, agentIndex, depth, alpha, beta)

        def maxValue(state, depth, alpha, beta):
            v = float('-inf')
            nextAgent = (0 + 1) % numAgents
            nextDepth = depth + 1 if nextAgent == 0 else depth
            for action in state.getLegalActions(0):
                successor = state.generateSuccessor(0, action)
                v = max(v, value(successor, nextAgent, nextDepth, alpha, beta))
                if v > beta:
                    return v
                alpha = max(alpha, v)
            return v

        def minValue(state, agentIndex, depth, alpha, beta):
            v = float('inf')
            nextAgent = (agentIndex + 1) % numAgents
            nextDepth = depth + 1 if nextAgent == 0 else depth
            for action in state.getLegalActions(agentIndex):
                successor = state.generateSuccessor(agentIndex, action)
                v = min(v, value(successor, nextAgent, nextDepth, alpha, beta))
                if v < alpha:
                    return v
                beta = min(beta, v)
            return v

        alpha = float('-inf')
        beta = float('inf')
        bestAction = legalActions[0]
        bestValue = float('-inf')
        nextAgent = 1 % numAgents
        nextDepth = 1 if nextAgent == 0 else 0

        for action in legalActions:
            successor = gameState.generateSuccessor(0, action)
            v = value(successor, nextAgent, nextDepth, alpha, beta)
            if v > bestValue:
                bestValue = v
                bestAction = action
            alpha = max(alpha, bestValue)

        return bestAction


# ----------------------------------------------------------------------
# Q4: Expectimax
# ----------------------------------------------------------------------
class ExpectimaxAgent(MultiAgentSearchAgent):
    """
    Q4: Thomas maximises; every Griever is a chance node.
    """

    def getAction(self, gameState):
        """
        Returns the expectimax action from gameState, searching self.depth
        plies. Model every Griever as choosing uniformly at random among its
        legal actions, so a Griever's value is the AVERAGE of its children.
        """
        numAgents = gameState.getNumAgents()
        legalActions = gameState.getLegalActions(0)
        if not legalActions:
            return None

        def value(state, agentIndex, depth):
            # Stop at the depth limit or when the game is over (even mid-ply)
            if depth == self.depth or state.isWin() or state.isLose():
                return self.evaluationFunction(state)

            actions = state.getLegalActions(agentIndex)
            if not actions:  # safety guard: nothing to expand
                return self.evaluationFunction(state)

            nextAgent = (agentIndex + 1) % numAgents
            # Depth increases only when it is Thomas's turn again
            nextDepth = depth + 1 if nextAgent == 0 else depth

            childValues = []
            for action in actions:
                successor = state.generateSuccessor(agentIndex, action)
                childValues.append(value(successor, nextAgent, nextDepth))

            if agentIndex == 0:                              # Thomas: max node
                return max(childValues)
            return sum(childValues) / len(childValues)       # Griever: chance node

        # Root: Thomas picks the action with the best expected value
        bestAction = legalActions[0]
        bestValue = float('-inf')
        nextAgent = 1 % numAgents
        nextDepth = 1 if nextAgent == 0 else 0

        for action in legalActions:
            successor = gameState.generateSuccessor(0, action)
            actionValue = value(successor, nextAgent, nextDepth)
            if actionValue > bestValue:   # strict '>' keeps the first of any ties
                bestValue = actionValue
                bestAction = action

        return bestAction


# ----------------------------------------------------------------------
# Q5: Evaluation function
# ----------------------------------------------------------------------

GRIEVER_DANGER = 150.0


def remainingTourSteps(state):
    """
    Estimate steps needed to collect all remaining keys
    and then reach the exit.
    """

    position = state.getRunnerPosition()
    remainingKeys = list(state.getKeys())

    totalSteps = 0

    while remainingKeys:

        nearestKey = None
        nearestDistance = float('inf')

        # Find the nearest remaining key.
        for key in remainingKeys:

            distance = state.mazeDistance(position, key)

            if distance < nearestDistance:
                nearestDistance = distance
                nearestKey = key

        if nearestKey is None:
            return float('inf')

        totalSteps += nearestDistance

        position = nearestKey
        remainingKeys.remove(nearestKey)

    # After collecting all keys, reach the exit.
    totalSteps += state.mazeDistance(position, state.getExit())

    return totalSteps


def betterEvaluationFunction(currentGameState):
    """
    Q5: a much better evaluation function for the search agents.

    Unlike the Q1 evaluation function, this one scores a STATE, not an
    action. Describe what it does here and in your report:

    DESCRIPTION: <write something here>
    Considers:
    1. Current score.
    2. Remaining keys.
    3. Distance to collect all keys and reach the exit.
    4. Distance from Grievers.
    5. Time remaining before sunset.
    """
    "*** YOUR CODE HERE ***"

    score = currentGameState.getScore()

    # Return actual score for terminal states.
    if currentGameState.isWin() or currentGameState.isLose():
        return score

    keys = currentGameState.getKeys()

    runnerPosition = currentGameState.getRunnerPosition()

    # Estimate the remaining route.
    steps = remainingTourSteps(currentGameState)

    # Reward collecting keys and escaping.
    value = score + 50 * len(keys) + 500 - 2 * steps

    # Penalize routes that cannot be completed before sunset.
    if steps > currentGameState.getTimeLeft():
        value -= 1000

    # Penalize nearby Grievers.
    for griever in currentGameState.getGrieverPositions():

        distance = currentGameState.mazeDistance(
            runnerPosition, griever
        )

        if distance < 1:
            distance = 1

        value -= GRIEVER_DANGER / (distance * distance)

    return value

# Abbreviation
better = betterEvaluationFunction