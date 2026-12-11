from environment import Environment, Needle
from pathlib import Path
from pyperplan import planner
from pyperplan.search import astar_search
from pyperplan.heuristics.relaxation import hFFHeuristic
from itertools import product
import numpy as np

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


    def generate_plan(self):

        # generates plan using Pyperplan
        plan = planner.search_plan(str(self.domain_file),str(self.problem_file),astar_search,hFFHeuristic)
        # clears previous plan
        self.plan = []
        # checks whether a valid plan was generated
        if plan is None:
            return None
        # extracts action names from Pyperplan operators
        for action in plan:
            self.plan.append(action.name)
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

    def check_reachability(self, direction_combination):

        # creates empty dictionary which will hold reachability results
        reachable = {}
        # stores unthreaded needles
        needles = self.environment.get_unthreaded_needles()
        # iterates through both needles and directions simultaneously
        if len(needles) != len(direction_combination):
            raise ValueError("Number of needles and directions do not match")
        for needle, direction in zip(needles, direction_combination):
            entry_point = needle.get_entry_point(reverse=direction)
            exit_point = needle.get_exit_point(reverse=direction)
            if direction == True:
                threading_direction = -needle.direction
            elif direction == False:
                threading_direction = needle.direction

            # Assumes all targets are reachable for symbolic planner testing
            psm1_entry = True
            psm1_exit = True
            psm2_entry = True
            psm2_exit = True

            # stores reachability results for each needle
            reachable[needle.name] = {"psm1_entry": psm1_entry,"psm1_exit": psm1_exit,"psm2_entry": psm2_entry,"psm2_exit": psm2_exit}
        return reachable

    def generate_problem(self, needle_order, reachable):

        # creates empty list to hold PDDL problem contents
        problem_lines = []
        # stores needles and arms in environment
        needles = self.environment.needles
        arms = ["psm1", "psm2"]
        # defines problem and domain
        problem_lines.append("(define (problem needle-threading-task)")
        problem_lines.append("(:domain needle-threading)")
        # opens objects section
        problem_lines.append("(:objects")
        # defines arm objects
        problem_lines.append("psm1 psm2 - arm")
        # defines needle objects
        needle_names = []
        for needle in needles:
            needle_names.append(needle.name)
        problem_lines.append(f"{' '.join(needle_names)} - needle")
        # closes objects section
        problem_lines.append(")")

        # opens initial state section
        problem_lines.append("(:init")
        # defines initial thread ownership
        for arm in arms:
            if self.environment.is_holding_thread(arm):
                problem_lines.append(f"(holding {arm})")
            else:
                problem_lines.append(f"(empty {arm})")
        # defines initial availability for arms
        for arm in arms:
            problem_lines.append(f"(available {arm})")
        # distinguishes between arms
        problem_lines.append("(different-arm psm1 psm2)")
        problem_lines.append("(different-arm psm2 psm1)")
        # defines initial needle threading states
        for needle in needles:
            if needle.threaded == True:
                problem_lines.append(f"(threaded {needle.name})")
            else:
                problem_lines.append(f"(unthreaded {needle.name})")
        # defines the first needle to be threaded
        if len(needle_order) > 0:
            problem_lines.append(f"(can-thread {needle_order[0]})")
            problem_lines.append(f"(active-threading {needle_order[0]})")
        # defines the order in which needles are threaded
        for i in range(len(needle_order) - 1):
            # allows for either needle 1 or needle 3 first
            current_needle = needle_order[i]
            next_needle = needle_order[i + 1]
            problem_lines.append(
                f"(next-needle {current_needle} {next_needle})"
            )
        # defines reachability predicates
        for needle_name in reachable:
            if reachable[needle_name]["psm1_entry"]:
                problem_lines.append(f"(reachable-entry psm1 {needle_name})")

            if reachable[needle_name]["psm1_exit"]:
                problem_lines.append(f"(reachable-exit psm1 {needle_name})")

            if reachable[needle_name]["psm2_entry"]:
                problem_lines.append(f"(reachable-entry psm2 {needle_name})")

            if reachable[needle_name]["psm2_exit"]:
                problem_lines.append(f"(reachable-exit psm2 {needle_name})")
        # closes initial state section
        problem_lines.append(")")

        # opens goal section
        problem_lines.append("(:goal (and")
        # defines goal of threading every needle
        for needle in needles:
            problem_lines.append(f"(threaded {needle.name})")
        # closes goal section
        problem_lines.append("))")
        # closes entire problem definition
        problem_lines.append(")")
        # combines all lines into a single string
        problem_text = "\n".join(problem_lines)
        # writes generated problem to PDDL file
        self.problem_file.write_text(problem_text, encoding="utf-8")

        return self.problem_file

    def get_insertion_point(self, needle, direction):

        # determines threading direction
        if direction == True:
            threading_direction = -needle.direction
        else:
            threading_direction = needle.direction

        # insertion offset from needle eye
        insertion_offset = 0.002

        # calculates insertion point
        insertion_point = (needle.eye_position - insertion_offset * threading_direction)

        return insertion_point

    def get_pull_through_point(self, needle, direction):

        # determines threading direction
        if direction == True:
            threading_direction = -needle.direction
        else:
            threading_direction = needle.direction

        # pull through offset from needle eye
        pull_through_offset = 0.015

        # calculates pull through point
        pull_through_point = (needle.eye_position + pull_through_offset * threading_direction)

        return pull_through_point

    def get_pushing_retreat_point(self, needle, direction):

        # determines threading direction
        if direction == True:
            threading_direction = -needle.direction
        else:
            threading_direction = needle.direction

        # pushing retreat offset from needle eye
        pushing_retreat_offset = 0.020

        # calculates pushing retreat point
        pushing_retreat_point = (needle.eye_position - pushing_retreat_offset * threading_direction)

        return pushing_retreat_point

    def get_receiving_retreat_point(self, needle, direction):

        #determines threading direction
        if direction == True:
            threading_direction = -needle.direction
        else:
            threading_direction = needle.direction

        # pushing retreat offset from needle eye
        receiving_retreat_offset = 0.020

        # calculates pushing retreat point
        receiving_retreat_point = (needle.eye_position + receiving_retreat_offset * threading_direction)

        return receiving_retreat_point

    


    def get_action_target(self, action_name, parameters, needle, direction):

        # returns the moving arm and its Cartesian destination for a motion action
        if action_name == "move-entry":
            arm = parameters[0]
            destination = needle.get_entry_point(reverse=direction)

        elif action_name == "move-exit":
            arm = parameters[0]
            destination = needle.get_exit_point(reverse=direction)

        elif action_name == "push":
            arm = parameters[0]
            destination = self.get_insertion_point(needle, direction)

        elif action_name == "thread-needle-through":
            arm = parameters[1]
            destination = self.get_pull_through_point(needle, direction)

        elif action_name == "move-back-pushing":
            arm = parameters[0]
            destination = self.get_pushing_retreat_point(needle, direction)

        elif action_name == "move-back-receiving":
            arm = parameters[0]
            destination = self.get_receiving_retreat_point(needle, direction)

        else:
            raise ValueError(f"Unknown action: {action_name}")

        return arm, destination

    def calculate_plan_cost(self, parsed_plan, direction_combination):

        # stores initial positions of each arm
        psm1_position = self.environment.get_arm_position("psm1").copy()
        psm2_position = self.environment.get_arm_position("psm2").copy()

        # initializes empty dictionary of needle directions
        needle_directions = {}

        # extracts unthreaded needles
        needles = self.environment.get_unthreaded_needles()

        # initializes total cost so far
        total_cost = 0.0

        # ensures each needle has a corresponding direction
        if len(needles) != len(direction_combination):
            raise ValueError("Number of needles and directions do not match")

        # iterates through both needles and directions simultaneously
        for needle, direction in zip(needles, direction_combination):
            needle_directions[needle.name] = direction

        # iterates through each action in the parsed plan
        for action in parsed_plan:

            action_name = action["action"]
            parameters = action["parameters"]

            # skips actions that do not involve Cartesian motion
            if action_name in ["grasp", "release", "advance-needle"]:
                continue

            # extracts needle and its corresponding threading direction
            needle_name = parameters[-1]
            needle = self.environment.get_needle(needle_name)
            direction = needle_directions[needle_name]

            # determines destination and moving arm
            arm, destination = self.get_action_target(action_name, parameters, needle, direction)

            # calculates distance traveled by PSM1
            if arm == "psm1":
                distance = np.linalg.norm(destination - psm1_position)
                psm1_position = destination.copy()

            # calculates distance traveled by PSM2
            elif arm == "psm2":
                distance = np.linalg.norm(destination - psm2_position)
                psm2_position = destination.copy()

            else:
                raise ValueError(f"Unknown arm: {arm}")

            # adds distance traveled to total cost
            total_cost += distance

        return total_cost

    def select_best_plan(self):

        # initializes best plan variables
        best_plan = None
        best_cost = float("inf")
        best_needle_order = None
        best_direction_combination = None

        # generates possible needle orders
        needle_orders = self.generate_needle_orders()

        # generates possible threading directions
        direction_combinations = self.generate_threading_directions()

        # iterates through every possible needle order
        for needle_order in needle_orders:

            # iterates through every possible threading direction combination
            for direction_combination in direction_combinations:

                # checks whether current configuration is reachable
                reachable = self.check_reachability(direction_combination)

                # generates PDDL problem for current configuration
                self.generate_problem(needle_order, reachable)

                # generates symbolic task plan
                plan = self.generate_plan()

                if plan is None:
                    continue

                # parses generated task plan
                parsed_plan = self.parse_plan()

                # calculates total Cartesian travel distance
                cost = self.calculate_plan_cost(parsed_plan,direction_combination)

                # compares current plan cost to best plan cost
                if cost < best_cost:

                    best_cost = cost
                    best_plan = parsed_plan
                    best_needle_order = needle_order.copy()
                    best_direction_combination = direction_combination

        # checks whether a feasible plan was found
        if best_plan is None:
            return None

        # stores information about best plan
        best_configuration = {"plan": best_plan,"cost": best_cost,"needle_order": best_needle_order,
            "direction_combination": best_direction_combination
        }

        return best_configuration

if __name__ == "__main__":

    # initializes needles
    needle1 = Needle(
        "needle1",
        [0.05, 0.03, 0.04],
        [1, 0, 0]
    )

    needle2 = Needle(
        "needle2",
        [0.06, 0.04, 0.05],
        [0, 0, 1]
    )

    needle3 = Needle(
        "needle3",
        [0.07, 0.05, 0.06],
        [0, 1, 0]
    )

    # initializes environment
    environment = Environment(
        needles=[needle1, needle2, needle3],
        psm1_position=[0.0, 0.0, 0.1],
        psm2_position=[0.1, 0.1, 0.1],
        holding_arm="psm1",
        needle_order=None
    )

    # initializes task planner
    task_planner = TaskPlanner(environment)


    # selects best task plan
    best_configuration = task_planner.select_best_plan()

    if best_configuration is None:

        print("No feasible plan found")

    else:

        print("\nBest needle order:")
        print(best_configuration["needle_order"])

        print("\nBest threading directions:")
        print(best_configuration["direction_combination"])

        print("\nBest plan cost:")
        print(f"{best_configuration['cost']:.4f} meters")

        print("\nBest task plan:")

        for action in best_configuration["plan"]:
            print(action)