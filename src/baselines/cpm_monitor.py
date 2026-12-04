"""Online execution of the repository's legacy CPM rule with common monitoring.

This is deliberately not textbook CPM: legacy path enumeration order, longest
fitting isolated-task insertion, and input-order leftovers are retained. Only
the next action/wait/monitor prefix is committed before observing and replanning.
"""
import networkx as nx

from src.core.scheduler import Scheduler
from src.models.dataclass import SimulationNode
from src.utils.config import EPSILON


def legacy_path_order(graph):
    """Exactly the legacy start/end/path enumeration, with stable first occurrence.

    A shared path node is dispatched once, not reexecuted for every path that
    contains it. Completed nodes are retained in the graph as timing anchors.
    """
    starts = [n for n in graph if graph.in_degree(n) == 0 and graph.out_degree(n)]
    ends = [n for n in graph if graph.out_degree(n) == 0 and graph.in_degree(n)]
    names = []
    for start in starts:
        for end in ends:
            for path in nx.all_simple_paths(graph, start, end):
                names.extend(path)
    return tuple(dict.fromkeys(names))


def original_name(name, original_names):
    """Keep split descendants in their original constrained/filler lineage."""
    while name not in original_names:
        if name.startswith("REMAIN_"):
            name = name[len("REMAIN_"):]
        elif name.startswith("EARLY_"):
            name = name[len("EARLY_"):]
        else:
            return None
    return name


def longest_fitting(predictions, remaining_interval):
    """Legacy interval filling: longest duration that also allows return travel.

    predictions is in original input order and contains (candidate, duration,
    return_navigation); stable max preserves the legacy tie-breaking rule.
    """
    feasible = [row for row in predictions
                if row[1] + row[2] <= remaining_interval + EPSILON]
    return max(feasible, key=lambda row: row[1])[0] if feasible else None


class MonitoredCPMScheduler(Scheduler):
    """Repository CPM decision rule, receding-horizon with shared observation."""

    def _score_expansion(self, current_node, candidate, all_candidates):
        # Same as EDF+Monitoring: no Ours beam heuristic or risk ranking.
        return 0, 0.0

    def _remember_legacy_structure(self, state):
        if hasattr(self, "_cpm_original_order"):
            return
        self._cpm_original_order = tuple(s.name for s in state.remaining_subtasks)
        self._cpm_original_names = set(self._cpm_original_order)
        self._cpm_path_order = legacy_path_order(state.constraints)
        self._cpm_linked = {
            name for name in self._cpm_original_order
            if name in state.constraints and state.constraints.degree(name) > 0
        }

    def _lineage(self, candidate):
        return original_name(candidate.subtask.name, self._cpm_original_names)

    def _simulate_search(self, init_state):
        self._begin_search_session()
        try:
            self._remember_legacy_structure(init_state)
            root = SimulationNode(parent_node=None, heuristic_cost=0.0, depth=0,
                                  tie_breaker=next(self._counter), state=init_state,
                                  risk_level=0)
            ready, pending = self.constraint_handler.get_feasible_candidates(root)
            forced = self._get_forced_followup_monitoring_candidate(root, ready)
            if forced is not None:
                return self._expand_single_subtask(root, forced, pending, ready)

            completed = {e.subtask.name for e in init_state.completed_entries}
            ready_names = {c.subtask.name for c in ready}
            candidates = []
            for c in ready + pending:
                name = c.subtask.name
                if name in completed:
                    continue
                if name in init_state.constraints and not completed.issuperset(
                        init_state.constraints.predecessors(name)):
                    continue
                if name not in ready_names and self._get_candidate_target_start_time(c) is None:
                    continue
                candidates.append(c)

            # These nodes have already been inserted by the common monitoring
            # mechanism. Complete that committed observation before its REMAIN
            # continuation or critical successor; do not create a new trigger.
            monitors = [c for c in candidates if c.subtask.subtask_type == "Monitor"]
            if monitors:
                return self._commit(root, monitors[0], pending, ready, ready_names)

            by_lineage = {}
            for c in candidates:
                name = self._lineage(c)
                if name is not None:
                    by_lineage.setdefault(name, c)

            # A completed predecessor remains a timing anchor, not a task to
            # repeat. Original path order is not changed by synthetic edges.
            target = next((by_lineage[name] for name in self._cpm_path_order
                           if name in by_lineage), None)
            fillers = [by_lineage[name] for name in self._cpm_original_order
                       if name not in self._cpm_linked and name in by_lineage
                       and by_lineage[name].subtask.name in ready_names]
            if target is not None:
                target_time = self._get_candidate_target_start_time(target)
                if (target.subtask.name in ready_names and
                        self._can_candidate_start_interaction_now(root, target)):
                    return self._commit(root, target, pending, ready, ready_names)
                if target_time is not None:
                    predictions = []
                    for c in fillers:
                        info = self.action_handler.get_actions_info(
                            root, c.subtask.execution.primitive_actions)
                        if not info or not info.success:
                            continue
                        predicted = init_state._replace(
                            current_time=init_state.current_time + info.cumulative_time,
                            scene_positions=info.scene_positions,
                            held_object=info.held_object,
                        )
                        node = root._replace(state=predicted)
                        actions = target.subtask.execution.primitive_actions or []
                        nav = 0.0
                        if actions and actions[0].startswith("NAVIGATE_TO"):
                            nav_info = self.action_handler.get_actions_info(node, actions[:1])
                            if not nav_info or not nav_info.success:
                                continue
                            nav = nav_info.cumulative_time
                        predictions.append((c, info.cumulative_time, nav))
                    # target_time is absolute and already accounts for the
                    # latest posterior residual edge + actual monitor end.
                    selected = longest_fitting(
                        predictions, float(target_time) - init_state.current_time)
                    if selected is not None:
                        return self._commit(root, selected, pending, ready, ready_names)
                return self._commit(root, target, pending, ready, ready_names)

            # The legacy scheduler handles isolated leftovers in input order.
            for c in fillers:
                child = self._commit(root, c, pending, ready, ready_names)
                if child is not None:
                    return child
            return None
        finally:
            self._end_search_session()

    def _commit(self, root, candidate, pending, ready, ready_names):
        if (candidate.subtask.name in ready_names and
                self._can_candidate_start_interaction_now(root, candidate)):
            return self._expand_single_subtask(root, candidate, pending, ready)
        return self._expand_single_wait(root, candidate, pending, ready)
