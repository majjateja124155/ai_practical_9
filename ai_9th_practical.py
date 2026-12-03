from dataclasses import dataclass
from typing import Set, List, Union, Optional


@dataclass(frozen=True)
class Predicate:
    """Represents a logical atom in STRIPS, e.g., ON(A, B) or CLEAR(C)."""
    name: str
    args: tuple

    def __str__(self) -> str:
        if not self.args:
            return self.name
        return f"{self.name}({', '.join(self.args)})"


@dataclass(frozen=True)
class Operator:
    """Represents a grounded STRIPS action with Preconditions, Add List, and Delete List."""
    name: str
    args: tuple
    preconditions: frozenset
    add_list: frozenset
    del_list: frozenset

    def __str__(self) -> str:
        return f"{self.name}({', '.join(self.args)})"


def P(name: str, *args: str) -> Predicate:
    """Helper to construct a Predicate cleanly."""
    return Predicate(name, args)


class BlocksWorldDomain:
    """Generates all grounded STRIPS operators for a given set of blocks."""

    def __init__(self, blocks: List[str]):
        self.blocks = blocks
        self.operators = self._generate_operators()

    def _generate_operators(self) -> List[Operator]:
        ops = []
        for x in self.blocks:
            # PICKUP(x): Pick up block x from the table
            ops.append(Operator(
                name="PICKUP",
                args=(x,),
                preconditions=frozenset({P("ONTABLE", x), P("CLEAR", x), P("ARMEMPTY")}),
                add_list=frozenset({P("HOLDING", x)}),
                del_list=frozenset({P("ONTABLE", x), P("CLEAR", x), P("ARMEMPTY")})
            ))

            # PUTDOWN(x): Put held block x down onto the table
            ops.append(Operator(
                name="PUTDOWN",
                args=(x,),
                preconditions=frozenset({P("HOLDING", x)}),
                add_list=frozenset({P("ONTABLE", x), P("CLEAR", x), P("ARMEMPTY")}),
                del_list=frozenset({P("HOLDING", x)})
            ))

            for y in self.blocks:
                if x == y:
                    continue
                # STACK(x, y): Place held block x onto clear block y
                ops.append(Operator(
                    name="STACK",
                    args=(x, y),
                    preconditions=frozenset({P("HOLDING", x), P("CLEAR", y)}),
                    add_list=frozenset({P("ON", x, y), P("CLEAR", x), P("ARMEMPTY")}),
                    del_list=frozenset({P("HOLDING", x), P("CLEAR", y)})
                ))

                # UNSTACK(x, y): Pick up block x from on top of block y
                ops.append(Operator(
                    name="UNSTACK",
                    args=(x, y),
                    preconditions=frozenset({P("ON", x, y), P("CLEAR", x), P("ARMEMPTY")}),
                    add_list=frozenset({P("HOLDING", x), P("CLEAR", y)}),
                    del_list=frozenset({P("ON", x, y), P("CLEAR", x), P("ARMEMPTY")})
                ))
        return ops


class GoalStackPlanner:
    """STRIPS Goal-Stack Planner with heuristic subgoal ordering."""

    def __init__(self, domain: BlocksWorldDomain):
        self.domain = domain

    def _select_operator(self, goal: Predicate, state: Set[Predicate]) -> Optional[Operator]:
        """Selects an operator that adds the target predicate, preferring fewest unsatisfied preconditions."""
        candidates = [op for op in self.domain.operators if goal in op.add_list]
        if not candidates:
            return None
        # Heuristic: pick the operator closest to being executable in the current state
        candidates.sort(key=lambda op: len(op.preconditions - state))
        return candidates[0]

    def _order_subgoals(self, goals: List[Predicate]) -> List[Predicate]:
        """Orders conjunctions so foundational predicates (e.g., ONTABLE, lower stack items) resolve first."""
        priority = {"ONTABLE": 0, "ON": 1, "CLEAR": 2, "HOLDING": 3, "ARMEMPTY": 4}
        return sorted(goals, key=lambda g: priority.get(g.name, 5))

    def plan(self, initial_state: Set[Predicate], goal_state: Set[Predicate], max_steps: int = 200) -> List[Operator]:
        state = set(initial_state)
        plan: List[Operator] = []
        # Stack elements can be a single Predicate, a list of Predicates (conjunction), or an Operator
        stack: List[Union[Predicate, List[Predicate], Operator]] = [
            self._order_subgoals(list(goal_state))
        ]
        for g in reversed(self._order_subgoals(list(goal_state))):
            stack.append(g)

        steps = 0
        while stack and steps < max_steps:
            steps += 1
            top = stack.pop()

            if isinstance(top, Operator):
                # Verify preconditions hold, then execute operator on current world state
                if top.preconditions.issubset(state):
                    state = (state - top.del_list) | top.add_list
                    plan.append(top)
                else:
                    raise RuntimeError(f"Preconditions failed when executing {top}")

            elif isinstance(top, list):
                # Conjunction check: if any subgoal was clobbered (Sussman Anomaly), re-push unsatisfied ones
                unsatisfied = [g for g in self._order_subgoals(top) if g not in state]
                if unsatisfied:
                    stack.append(top)
                    for g in reversed(unsatisfied):
                        stack.append(g)

            elif isinstance(top, Predicate):
                # Single subgoal: if already true in current state, nothing to do
                if top in state:
                    continue

                op = self._select_operator(top, state)
                if op is None:
                    raise RuntimeError(f"No operator can achieve subgoal {top}")

                # Push operator, its precondition conjunction, and individual unsatisfied preconditions
                stack.append(op)
                ordered_pre = self._order_subgoals(list(op.preconditions))
                stack.append(ordered_pre)
                for pre in reversed(ordered_pre):
                    if pre not in state:
                        stack.append(pre)

        if steps >= max_steps:
            raise RuntimeError("Planner exceeded maximum step limit.")

        return plan


def main():
    blocks = ["A", "B", "C"]
    domain = BlocksWorldDomain(blocks)
    planner = GoalStackPlanner(domain)

    # Classic Sussman Anomaly Instance:
    # Initial State: C is on A; A and B are on the table; B and C are clear; arm is empty.
    initial_state = {
        P("ONTABLE", "A"),
        P("ONTABLE", "B"),
        P("ON", "C", "A"),
        P("CLEAR", "B"),
        P("CLEAR", "C"),
        P("ARMEMPTY"),
    }

    # Goal State: Stack A on B, and B on C (A -> B -> C -> Table)
    goal_state = {
        P("ON", "A", "B"),
        P("ON", "B", "C"),
        P("ONTABLE", "C"),
    }

    print("=== STRIPS Goal-Stack Planning (Blocks World) ===\n")
    print("Initial State:", ", ".join(sorted(str(p) for p in initial_state)))
    print("Goal State:   ", ", ".join(sorted(str(p) for p in goal_state)))

    action_plan = planner.plan(initial_state, goal_state)

    print(f"\nGenerated Plan ({len(action_plan)} steps):")
    for step_num, action in enumerate(action_plan, start=1):
        print(f"  {step_num}. {action}")


if __name__ == "__main__":
    main()
