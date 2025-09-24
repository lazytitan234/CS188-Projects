# search.py
# ---------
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


"""
In search.py, you will implement generic search algorithms which are called by
Pacman agents (in searchAgents.py).
"""

import util

class SearchProblem:
    """
    This class outlines the structure of a search problem, but doesn't implement
    any of the methods (in object-oriented terminology: an abstract class).

    You do not need to change anything in this class, ever.
    """

    def getStartState(self):
        """
        Returns the start state for the search problem.
        """
        util.raiseNotDefined()

    def isGoalState(self, state):
        """
          state: Search state

        Returns True if and only if the state is a valid goal state.
        """
        util.raiseNotDefined()

    def getSuccessors(self, state):
        """
          state: Search state

        For a given state, this should return a list of triples, (successor,
        action, stepCost), where 'successor' is a successor to the current
        state, 'action' is the action required to get there, and 'stepCost' is
        the incremental cost of expanding to that successor.
        """
        util.raiseNotDefined()

    def getCostOfActions(self, actions):
        """
         actions: A list of actions to take

        This method returns the total cost of a particular sequence of actions.
        The sequence must be composed of legal moves.
        """
        util.raiseNotDefined()


def tinyMazeSearch(problem):
    """
    Returns a sequence of moves that solves tinyMaze.  For any other maze, the
    sequence of moves will be incorrect, so only use this for tinyMaze.
    """
    from game import Directions
    s = Directions.SOUTH
    w = Directions.WEST
    return  [s, s, w, s, w, w, s, w]

def depthFirstSearch(problem: SearchProblem):
    """
    Search the deepest nodes in the search tree first.

    Your search algorithm needs to return a list of actions that reaches the
    goal. Make sure to implement a graph search algorithm.

    To get started, you might want to try some of these simple commands to
    understand the search problem that is being passed in:

    print("Start:", problem.getStartState())
    print("Is the start a goal?", problem.isGoalState(problem.getStartState()))
    print("Start's successors:", problem.getSuccessors(problem.getStartState()))
    """

    """
    problem object should contain everything needed for this part 
    
    a state is a tuple containing x y coordinates

    getSuccessor returns neighbouring states, how to get there, and cost to get there

    general strat should be to 
    1. first check if start state is goal state. if yes, solution found, if not, proceed
    2. add start state to a stack
    3. while stack is not empty, pop top item off the stack
        1. mark it
        2. add its unmarked neighbours to the stack
        3. for each unmarked neighbours, add a set of directions to get to it from source 
        4. check if the popped state is goal state. if it is, break
    4. reconstruct path and return 

    """

    from util import Stack

    fringe = Stack() #contains a bunch of searchNodes (state + path to get there)
    visitedStates = [] #contains visited states

    currentState = problem.getStartState()
    currentSearchNode = [currentState, []]
   
    fringe.push(currentSearchNode)
    while (not fringe.isEmpty()):
        currentSearchNode = fringe.pop()
        if problem.isGoalState(currentSearchNode[0]):
            return currentSearchNode[1] 
        visitedStates.append(currentSearchNode[0])
        for successor in problem.getSuccessors(currentSearchNode[0]):
            newState = successor[0]
            if newState in visitedStates:
                continue 
            path = currentSearchNode[1] + [successor[1]]
            newSearchNode = [newState, path]
            fringe.push(newSearchNode)


def breadthFirstSearch(problem: SearchProblem):
    """Search the shallowest nodes in the search tree first."""
    from util import Queue

    fringe = Queue()
    visitedStates = set()              

    start = problem.getStartState()
    fringe.push((start, []))
    visitedStates.add(start)        

    while not fringe.isEmpty():
        state, path = fringe.pop()

        if problem.isGoalState(state):
            return path

        for succ, action, _ in problem.getSuccessors(state):
            if succ not in visitedStates:   
                visitedStates.add(succ)      
                fringe.push((succ, path + [action]))


def uniformCostSearch(problem: SearchProblem):
    """Search the node of least total cost first."""
    from util import PriorityQueue

    fringe = PriorityQueue()            

    start = problem.getStartState()
    fringe.push((start, [], 0), 0)
    cheapestCost = {start: 0}        

    while not fringe.isEmpty():
        state, path, totalCost = fringe.pop()

        if problem.isGoalState(state):
            return path

        for succ, action, cost in problem.getSuccessors(state):
            if succ in cheapestCost and totalCost + cost >= cheapestCost[succ]:
                continue  
            else:
                cheapestCost[succ] = totalCost + cost
                fringe.push((succ, path + [action], totalCost + cost), totalCost + cost)

def nullHeuristic(state, problem=None):
    """
    A heuristic function estimates the cost from the current state to the nearest
    goal in the provided SearchProblem.  This heuristic is trivial.
    """
    return 0

def aStarSearch(problem: SearchProblem, heuristic=nullHeuristic):
    """Search the node that has the lowest combined cost and heuristic first."""
    from util import PriorityQueue

    fringe = PriorityQueue()            

    start = problem.getStartState()
    fringe.push((start, [], 0), 0)
    cheapestCost = {start: 0} #cheapest way to get to a given state from start state       

    while not fringe.isEmpty():
        state, path, totalCost = fringe.pop()

        if problem.isGoalState(state):
            return path

        for succ, action, cost in problem.getSuccessors(state):
            if succ in cheapestCost and totalCost + cost >= cheapestCost[succ]:
                continue  
            else:
                cheapestCost[succ] = totalCost + cost
                estimatedCost = heuristic(succ, problem)
                fringe.push((succ, path + [action], totalCost + cost), totalCost + cost + estimatedCost)


# Abbreviations
bfs = breadthFirstSearch
dfs = depthFirstSearch
astar = aStarSearch
ucs = uniformCostSearch
