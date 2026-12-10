from environment import Environment, Needle
from pathlib import Path
from pyperplan import planner
from pyperplan.search import astar_search
from pyperplan.heuristics.relaxation import hFFHeuristic
from itertools import product

class TaskPlanner: 

    def __init__(self, environment):

        # Stores environment object
        self.environment = environment

        # Paths to PDDL files
        directory = Path(__file__).resolve().parent

        self.domain_file = directory / "domain.pddl"
        self.problem_file = directory / "problem.pddl"

        # Stores generated plan
        self.plan = []


    def generatePath(self):
        # generates an A* solution based on contraints given in domain and problem files
        solution = planner.search_plan(str(self.domain_file), str(self.problem_file), astar_search, hFFHeuristic)

        # if no valid A* path is found
        if solution is None:
            print("No solution found")
            # resets plan to empty to look for different solution
            self.plan = []
            return None
        # initializes an empty list of plans
        self.plan = []
        # appends actions given by A* solution to list of plans
        for action in solution:
            self.plan.append(action)
        
        return self.plan

    def parse_plan(self):

        parsed_plan = []
        # iterates through strings contained in plan list
        for string in self.plan:
            # removes opening and closing parentheses
            string = string.strip("()")
            # turns string into individual words
            words = string.split()
            # extracts the first word from list of strings
            action = words[0]
            # extracts all remaining words from list of strings
            parameters = words[1:]
            # creates dictionary assigning actions and parameters
            action_config = {"action": action,"parameters": parameters}
            # appends each parsed plan to parsed_plan list
            parsed_plan.append(action_config)

        return parsed_plan

    def generate_needle_orders(self):

        # if there is a needle order specified in the environment file, return it
        if self.environment.needle_order is not None:
            return [self.environment.needle_order]
        #otherwise if there is no order, append all needles into a list of needles
        elif self.environment.needle_order is None:
            needle_list = []
            for needle in self.environment.needles:
                needle_list.append(needle.name)
            # also creates a reverse order of needles
            reverse_needle_order = needle_list[::-1]
            needle_orders = []
            needle_orders.append(needle_list)
            needle_orders.append(reverse_needle_order)

        return needle_orders


    def generate_threading_directions(self):
        # stores number of needles
        needle_number = len(self.environment.get_unthreaded_needles())
        # initializes possible directions for needle threading as either forward or reverse
        possible_directions = [False, True]
        # generates all possible combinations
        direction_combinations = list(product(possible_directions, repeat=needle_number))

        return direction_combinations

    
    

