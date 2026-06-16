import heapq
import random
from dataclasses import dataclass
from typing import List, Tuple, Dict, Set, Optional

# =====================================================================
# CO1: PROBLEM FORMULATION, KNOWLEDGE REPRESENTATION, & DATACLASSES
# =====================================================================
# State formulation, typing hints, and clear data representation [cite: 4, 13]

@dataclass(frozen=True)
class State:
    """Represents a coordinate state of a robot in the grid environment[cite: 4, 13]."""
    x: int
    y: int

class ExplainableTraceLogger:
    """Manages step-by-step reasoning traces and constraint failures for XAI[cite: 4, 13, 125]."""
    def __init__(self):
        self.traces: List[str] = []

    def log(self, message: str):
        self.traces.append(message)

    def print_trace(self):
        print("\n" + "="*60)
        print("EXPLAINABLE AI (XAI) REASONING TRACE & VALIDATION [cite: 13, 37]")
        print("="*60)
        for trace in self.traces:
            print(f" -> {trace}")
        print("="*60 + "\n")


# =====================================================================
# CO3 & CO6: CONSTRAINT SATISFACTION PROBLEM (CSP) FILTERING
# =====================================================================
# Validates moves against constraints (obstacles, boundaries) before searching.

class NavigationCSP:
    def __init__(self, grid_size: int, obstacles: Set[Tuple[int, int]], logger: ExplainableTraceLogger):
        self.grid_size = grid_size
        self.obstacles = obstacles  # Knowledge Representation [cite: 4, 13]
        self.logger = logger

    def is_consistent(self, next_state: State) -> bool:
        """
        Applies Arc Consistency / Forward Checking intuition to filter out invalid moves[cite: 4, 91, 145].
        Produces explicit constraint explanations on failure[cite: 4, 13, 42].
        """
        # Rule 1: Grid boundary constraint
        if not (0 <= next_state.x < self.grid_size and 0 <= next_state.y < self.grid_size):
            self.logger.log(f"[CSP Failure] State ({next_state.x}, {next_state.y}) violated BOUNDARY constraints[cite: 13, 42].")
            return False
        
        # Rule 2: Obstacle avoidance constraint
        if (next_state.x, next_state.y) in self.obstacles:
            self.logger.log(f"[CSP Failure] State ({next_state.x}, {next_state.y}) violated COLLISION AVOIDANCE with obstacle[cite: 13, 42].")
            return False
            
        return True


# =====================================================================
# CO2: INFORMED SEARCH (A* ALGORITHM & HEURISTICS)
# =====================================================================
# Implements A* with an admissible/consistent Manhattan distance heuristic[cite: 4, 76, 79].

class PathFinder:
    def __init__(self, csp: NavigationCSP, logger: ExplainableTraceLogger):
        self.csp = csp
        self.logger = logger

    def manhattan_heuristic(self, current: State, goal: State) -> int:
        """
        Admissible and consistent heuristic function[cite: 4, 76, 79].
        h(n) <= true cost, satisfying admissibility[cite: 79].
        """
        return abs(current.x - goal.x) + abs(current.y - goal.y)

    def plan_path(self, start: State, goal: State) -> Optional[List[State]]:
        """Performs A* Search integrated with CSP filtering[cite: 13, 117]."""
        self.logger.log(f"[Search Engine] Initiating pathfinding from {start} to {goal} using A*[cite: 13, 76].")
        
        # Priority Queue elements: (f_score, state_counter, current_state, path_taken)
        # Using counter as a tie-breaking helper mechanism [cite: 4, 79]
        open_set = []
        counter = 0
        heapq.heappush(open_set, (self.manhattan_heuristic(start, goal), counter, start, [start]))
        
        visited: Set[State] = set()
        node_expansions = 0  # For Empirical Profiling [cite: 4, 18, 86]

        while open_set:
            f_score, _, current, path = heapq.heappop(open_set)
            node_expansions += 1

            if current == goal:
                self.logger.log(f"[Search Success] Goal reached! Path length: {len(path)-1}. Node Expansions: {node_expansions}[cite: 18, 68].")
                return path

            if current in visited:
                continue
            visited.add(current)

            # Define valid transitions (Up, Down, Left, Right) [cite: 4, 68]
            moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]
            for dx, dy in moves:
                neighbor = State(current.x + dx, current.y + dy)
                
                # Intertwining CO3 (CSP) with CO2 (Search) [cite: 13, 117]
                if self.csp.is_consistent(neighbor) and neighbor not in visited:
                    g_score = len(path) # Edge cost is 1 per grid move [cite: 68]
                    h_score = self.manhattan_heuristic(neighbor, goal)
                    next_f = g_score + h_score
                    
                    counter += 1
                    heapq.heappush(open_set, (next_f, counter, neighbor, path + [neighbor]))
        
        self.logger.log("[Search Failure] No reachable path found due to constraint deadlocks[cite: 42, 96].")
        return None


# =====================================================================
# CO5: PROBABILISTIC INFERENCE & EXPECTED UTILITY
# =====================================================================
# Tracks environmental uncertainty (sensor noise/stochastic actions) using Markov concepts[cite: 4, 115].

class EnvironmentUncertaintyTracker:
    def __init__(self, logger: ExplainableTraceLogger):
        self.logger = logger
        # Transition matrix representing slippage: P(Intentional Move) = 0.8, P(Slippage) = 0.2 [cite: 4, 107]
        self.transition_reliability = 0.8 

    def evaluate_risk_utility(self, state: State) -> float:
        """
        Calculates the expected utility of a state balancing reward and risk.
        Expected Utility = P(Success)*Utility(Success) + P(Failure)*Utility(Failure) [cite: 4, 130]
        """
        base_utility = 100.0
        # Simulating higher risk/noise around central coordinates as a tracking sample case [cite: 4, 13, 115]
        risk_factor = 30.0 if (state.x == 2 or state.y == 2) else 0.0
        
        expected_utility = (self.transition_reliability * base_utility) - ((1 - self.transition_reliability) * risk_factor)
        self.logger.log(f"[Probabilistic Inference] State {state} Expected Utility calculated as {expected_utility:.2f}[cite: 13, 130].")
        return expected_utility


# =====================================================================
# CO4: ADVERSARIAL DECISION MAKING (MINIMAX CONCEPT)
# =====================================================================
# Evaluates safe alternatives when encountering dynamic, conflicting interactions[cite: 4, 13, 101].

class MultiAgentDecisionEngine:
    def __init__(self, tracker: EnvironmentUncertaintyTracker, logger: ExplainableTraceLogger):
        self.tracker = tracker
        self.logger = logger

    def minimax_decision(self, paths: List[List[State]]) -> List[State]:
        """
        Uses an evaluation function concept to select policies under adversarial constraints[cite: 4, 13].
        Chooses the path that maximizes the minimum expected utility across states[cite: 4, 13].
        """
        best_path = []
        best_min_utility = float('-inf')

        self.logger.log("[Adversarial/Policy Selection] Running policy selection over available paths[cite: 4, 108].")
        
        for idx, path in enumerate(paths):
            if not path:
                continue
            # Calculate the minimum utility state along this track (Adversarial nature of environment) [cite: 4, 101]
            min_path_utility = min(self.tracker.evaluate_risk_utility(state) for state in path)
            self.logger.log(f" -> Path option {idx} possesses a minimum bottleneck expected utility of: {min_path_utility:.2f}[cite: 4, 130].")
            
            if min_path_utility > best_min_utility:
                best_min_utility = min_path_utility
                best_path = path

        self.logger.log(f"[Policy Complete] Safest utility route selected with bottleneck threshold: {best_min_utility:.2f}[cite: 4, 108].")
        return best_path


# =====================================================================
# CO6: PIPELINE INTEGRATION & EXECUTIVE RUNNER
# =====================================================================
# Combines representation + search + CSP + uncertainty + decision logic[cite: 13, 37].

def run_integrated_ai_pipeline():
    logger = ExplainableTraceLogger()
    
    # 1. Knowledge Representation Setup [cite: 4, 13]
    grid_size = 5
    obstacle_map = {(1, 1), (1, 2), (3, 3)} 
    start_pos = State(0, 0)
    goal_pos = State(4, 4)
    
    logger.log(f"[System Init] Core pipeline initialized on a {grid_size}x{grid_size} grid map[cite: 13, 119].")

    # 2. Instantiate Components [cite: 119]
    csp_validator = NavigationCSP(grid_size, obstacle_map, logger)
    planner = PathFinder(csp_validator, logger)
    uncertainty_tracker = EnvironmentUncertaintyTracker(logger)
    decision_engine = MultiAgentDecisionEngine(uncertainty_tracker, logger)

    # 3. Simulate Path Discovery across alternate configurations [cite: 18, 127]
    # Route 1: Core Planned Pathway
    path_option_A = planner.plan_path(start_pos, goal_pos)
    
    # Route 2: Alternative simulated path navigating through risk zones (x=2, y=2)
    path_option_B = [State(0,0), State(1,0), State(2,0), State(2,1), State(2,2), State(2,3), State(2,4), State(3,4), State(4,4)]
    
    # 4. Apply Adversarial Policy Selection Over Choices [cite: 4, 108]
    final_execution_path = decision_engine.minimax_decision([path_option_A, path_option_B])
    
    # Print the resulting coordinate chain
    print("FINAL EXECUTION PATH COMPLETED:")
    print(" -> ".join([f"({s.x}, {s.y})" for s in final_execution_path]))

    # 5. Output full explainability traces 
    logger.print_trace()

if __name__ == "__main__":
    run_integrated_ai_pipeline()