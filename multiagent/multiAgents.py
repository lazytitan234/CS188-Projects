# multiAgents.py
# --------------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


from util import manhattanDistance
from game import Directions
import random, util

from game import Agent
from pacman import GameState

class ReflexAgent(Agent):
    """
    A reflex agent chooses an action at each choice point by examining
    its alternatives via a state evaluation function.

    The code below is provided as a guide.  You are welcome to change
    it in any way you see fit, so long as you don't touch our method
    headers.
    """


    def getAction(self, gameState: GameState):
        """
        You do not need to change this method, but you're welcome to.

        getAction chooses among the best options according to the evaluation function.

        Just like in the previous project, getAction takes a GameState and returns
        some Directions.X for some X in the set {NORTH, SOUTH, WEST, EAST, STOP}
        """
        # Collect legal moves and successor states
        legalMoves = gameState.getLegalActions()

        # Choose one of the best actions
        scores = [self.evaluationFunction(gameState, action) for action in legalMoves]
        bestScore = max(scores)
        bestIndices = [index for index in range(len(scores)) if scores[index] == bestScore]
        chosenIndex = random.choice(bestIndices) # Pick randomly among the best

        "Add more of your code here if you want to"

        return legalMoves[chosenIndex]

    def evaluationFunction(self, currentGameState: GameState, action):
        """
        Design a better evaluation function here.

        The evaluation function takes in the current and proposed successor
        GameStates (pacman.py) and returns a number, where higher numbers are better.

        The code below extracts some useful information from the state, like the
        remaining food (newFood) and Pacman position after moving (newPos).
        newScaredTimes holds the number of moves that each ghost will remain
        scared because of Pacman having eaten a power pellet.

        Print out these variables to see what you're getting, then combine them
        to create a masterful evaluation function.
        """
        # Useful information you can extract from a GameState (pacman.py)
        successorGameState = currentGameState.generatePacmanSuccessor(action) #object
        newPos = successorGameState.getPacmanPosition() #tuple
        newFood = successorGameState.getFood().asList() #list of tuples
        newGhostStates = successorGameState.getGhostStates() #object
        newGhostPositions = successorGameState.getGhostPositions() #list of tuples
        newScaredTimes = [ghostState.scaredTimer for ghostState in newGhostStates] #list

        "*** YOUR CODE HERE ***"
        #general strat is we don't plan ahead, just do one step at a time
        #don't step into a ghost
        #make a step that reduces the manhattan distance to all food
        for ghostPos in newGhostPositions:
            if newPos == ghostPos:
                return 0

        if newPos in currentGameState.getFood().asList():
            return 100
        
        listOfManDist = []
        for foodPos in newFood:
            listOfManDist.append(manhattanDistance(newPos, foodPos))
        smallestManDist = min(listOfManDist)
        return 1/smallestManDist
            
def scoreEvaluationFunction(currentGameState: GameState):
    """
    This default evaluation function just returns the score of the state.
    The score is the same one displayed in the Pacman GUI.

    This evaluation function is meant for use with adversarial search agents
    (not reflex agents).
    """
    return currentGameState.getScore()

class MultiAgentSearchAgent(Agent):
    """
    This class provides some common elements to all of your
    multi-agent searchers.  Any methods defined here will be available
    to the MinimaxPacmanAgent, AlphaBetaPacmanAgent & ExpectimaxPacmanAgent.

    You *do not* need to make any changes here, but you can if you want to
    add functionality to all your adversarial search agents.  Please do not
    remove anything, however.

    Note: this is an abstract class: one that should not be instantiated.  It's
    only partially specified, and designed to be extended.  Agent (game.py)
    is another abstract class.
    """

    def __init__(self, evalFn = 'scoreEvaluationFunction', depth = '2'):
        self.index = 0 # Pacman is always agent index 0
        self.evaluationFunction = util.lookup(evalFn, globals())
        self.depth = int(depth)

class MinimaxAgent(MultiAgentSearchAgent):
    """
    Your minimax agent (question 2)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action from the current gameState using self.depth
        and self.evaluationFunction.

        Here are some method calls that might be useful when implementing minimax.

        gameState.getLegalActions(agentIndex):
        Returns a list of legal actions for an agent
        agentIndex=0 means Pacman, ghosts are >= 1

        gameState.generateSuccessor(agentIndex, action):
        Returns the successor game state after an agent takes an action

        gameState.getNumAgents():
        Returns the total number of agents in the game

        gameState.isWin():
        Returns whether or not the game state is a winning state

        gameState.isLose():
        Returns whether or not the game state is a losing state
        """

        numAgents = gameState.getNumAgents()
        depth = self.depth

        def value(state, agentIndex, depthLeft):
            # terminal / cutoff
            if state.isWin() or state.isLose() or depthLeft == 0:
                return self.evaluationFunction(state)

            if agentIndex == 0:
                return maxValue(state, depthLeft)
            else:
                return minValue(state, agentIndex, depthLeft)

        def maxValue(state, depthLeft):
            v = float('-inf')
            actions = state.getLegalActions(0)
            if not actions:
                return self.evaluationFunction(state)
            for a in actions:
                succ = state.generateSuccessor(0, a)
                v = max(v, value(succ, 1, depthLeft))   # next agent is first ghost
            return v

        def minValue(state, agentIndex, depthLeft):
            v = float('inf')
            actions = state.getLegalActions(agentIndex)
            if not actions:
                return self.evaluationFunction(state)
            for a in actions:
                succ = state.generateSuccessor(agentIndex, a)
                nextAgent = agentIndex + 1
                nextDepth = depthLeft
                if nextAgent == numAgents:        # last ghost -> back to Pacman
                    nextAgent = 0
                    nextDepth = depthLeft - 1     # only decrement here
                v = min(v, value(succ, nextAgent, nextDepth))
            return v

        # Choose the action that maximizes the value from the root
        bestScore = float('-inf')
        bestActions = []
        for a in gameState.getLegalActions(0):
            succ = gameState.generateSuccessor(0, a)
            score = value(succ, 1, depth)  # after Pacman, first ghost moves
            if score > bestScore:
                bestScore = score
                bestActions = [a]
            elif score == bestScore:
                bestActions.append(a)

        return random.choice(bestActions) if bestActions else Directions.STOP

class AlphaBetaAgent(MultiAgentSearchAgent):
    """
    Your minimax agent with alpha-beta pruning (question 3)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the minimax action using self.depth and self.evaluationFunction
        """
        
        numAgents = gameState.getNumAgents()
        depth = self.depth

        def value(state, agentIndex, depthLeft, alpha, beta):
            # terminal / cutoff
            if state.isWin() or state.isLose() or depthLeft == 0:
                return self.evaluationFunction(state)

            if agentIndex == 0:
                return maxValue(state, depthLeft, alpha, beta)
            else:
                return minValue(state, agentIndex, depthLeft, alpha, beta)

        def maxValue(state, depthLeft, alpha, beta):
            v = float('-inf')
            actions = state.getLegalActions(0)
            if not actions:
                return self.evaluationFunction(state)
            for a in actions:
                succ = state.generateSuccessor(0, a)
                v = max(v, value(succ, 1, depthLeft, alpha, beta))
                if v > beta:            # prune
                    return v
                alpha = max(alpha, v)
            return v

        def minValue(state, agentIndex, depthLeft, alpha, beta):
            v = float('inf')
            actions = state.getLegalActions(agentIndex)
            if not actions:
                return self.evaluationFunction(state)
            for a in actions:
                succ = state.generateSuccessor(agentIndex, a)
                nextAgent = agentIndex + 1
                nextDepth = depthLeft
                if nextAgent == numAgents:   # last ghost -> back to Pacman
                    nextAgent = 0
                    nextDepth = depthLeft - 1
                v = min(v, value(succ, nextAgent, nextDepth, alpha, beta))
                if v < alpha:           # prune
                    return v
                beta = min(beta, v)
            return v

        # Root: choose best action and update alpha between siblings
        bestScore = float('-inf')
        bestActions = []
        alpha, beta = float('-inf'), float('inf')

        for a in gameState.getLegalActions(0):
            succ = gameState.generateSuccessor(0, a)
            score = value(succ, 1, depth, alpha, beta)
            if score > bestScore:
                bestScore = score
                bestActions = [a]
            elif score == bestScore:
                bestActions.append(a)
            alpha = max(alpha, bestScore)   # tighten alpha at root

        return random.choice(bestActions) if bestActions else Directions.STOP
            

class ExpectimaxAgent(MultiAgentSearchAgent):
    """
      Your expectimax agent (question 4)
    """

    def getAction(self, gameState: GameState):
        """
        Returns the expectimax action using self.depth and self.evaluationFunction

        All ghosts should be modeled as choosing uniformly at random from their
        legal moves.
        """
        numAgents = gameState.getNumAgents()
        depth = self.depth

        def value(state, agentIndex, depthLeft):
            # terminal / cutoff
            if state.isWin() or state.isLose() or depthLeft == 0:
                return self.evaluationFunction(state)

            if agentIndex == 0:
                return maxValue(state, depthLeft)
            else:
                return expValue(state, agentIndex, depthLeft)

        def maxValue(state, depthLeft):
            v = float('-inf')
            actions = state.getLegalActions(0)
            if not actions:
                return self.evaluationFunction(state)
            for a in actions:
                succ = state.generateSuccessor(0, a)
                v = max(v, value(succ, 1, depthLeft))   # next agent is first ghost
            return v

        def expValue(state, agentIndex, depthLeft):
            v = 0
            actions = state.getLegalActions(agentIndex)
            if not actions:
                return self.evaluationFunction(state)
            for a in actions:
                succ = state.generateSuccessor(agentIndex, a)
                nextAgent = agentIndex + 1
                nextDepth = depthLeft
                if nextAgent == numAgents:        # last ghost -> back to Pacman
                    nextAgent = 0
                    nextDepth = depthLeft - 1     # only decrement here
                p = 1 / len(actions)
                v += p * value(succ, nextAgent, nextDepth)
            return v

        # Choose the action that maximizes the value from the root
        bestScore = float('-inf')
        bestActions = []
        for a in gameState.getLegalActions(0):
            succ = gameState.generateSuccessor(0, a)
            score = value(succ, 1, depth)  # after Pacman, first ghost moves
            if score > bestScore:
                bestScore = score
                bestActions = [a]
            elif score == bestScore:
                bestActions.append(a)

        return random.choice(bestActions) if bestActions else Directions.STOP

def betterEvaluationFunction(currentGameState: GameState):
    """
    Your extreme ghost-hunting, pellet-nabbing, food-gobbling, unstoppable
    evaluation function (question 5).

    DESCRIPTION: <write something here so we know what you did>
    """
    if currentGameState.isLose():
        return float('inf')
    elif currentGameState.isWin():
        return float('inf')
    else:
        totalManDist = 0
        pacmanPos = currentGameState.getPacmanPosition() #tuple
        food = currentGameState.getFood().asList() #list of tuples
        allGhostPos = currentGameState.getGhostPositions()
        distToClosestGhost = 10000

        for ghostPos in allGhostPos:
            distToGhost = manhattanDistance(pacmanPos, ghostPos)
            if distToGhost < distToClosestGhost:
                distToClosestGhost = distToGhost

        for foodPos in food:
            totalManDist += manhattanDistance(pacmanPos, foodPos)

        if distToClosestGhost > 10:
            return 1 / (totalManDist + len(food)) 
            
        return distToClosestGhost / (totalManDist + len(food)) 
    

# Abbreviation
better = betterEvaluationFunction
