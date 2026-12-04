"""Online EDF using the common monitoring and execution machinery, without beam selection."""
from src.core.scheduler import Scheduler
from src.models.dataclass import SimulationNode, SchedulerState
from src.models.task import Subtask


def edf_deadline(
    subtask: Subtask,
    current_state: SchedulerState,
    nav_time: float,
    execution_time: float,
) -> float:
    """Compute the EDF release target using interaction-start semantics."""

    constraints = current_state.constraints
    current_time = current_state.current_time
    incoming_edges = list(constraints.in_edges(subtask.name, data=True))
    deadline = current_time + execution_time
    if incoming_edges:
        critical_edges = [
            (source_name, target_name, data)
            for source_name, target_name, data in incoming_edges
            if data.get("info", {}).get("IsCritical", False)
        ]
        if critical_edges:
            critical_deadlines = []
            for source_name, _, data in critical_edges:
                predecessor_end_time = next(
                    (
                        entry.schedule_end_time
                        for entry in current_state.completed_entries
                        if entry.subtask.name == source_name
                    ),
                    current_time,
                )
                critical_deadlines.append(
                    predecessor_end_time + float(data["info"]["Interval"])
                )
            deadline = max(critical_deadlines)
        else:
            non_critical_deadlines = []
            for source_name, _, data in incoming_edges:
                predecessor_end_time = next(
                    (
                        entry.schedule_end_time
                        for entry in current_state.completed_entries
                        if entry.subtask.name == source_name
                    ),
                    current_time,
                )
                non_critical_deadlines.append(
                    predecessor_end_time + float(data["info"]["Interval"])
                )
            deadline = max(non_critical_deadlines)
    return deadline


class MonitoredEDFScheduler(Scheduler):
    """Commit the EDF decision (or its required wait/monitor prefix), then replan."""

    def _score_expansion(self, current_node, candidate, all_candidates):
        # Construction of execution states is shared; their beam scores are unused here.
        return 0, 0.0

    def _simulate_search(self, init_state):
        self._begin_search_session()
        try:
            root = SimulationNode(parent_node=None, heuristic_cost=0.0, depth=0,
                                  tie_breaker=next(self._counter), state=init_state, risk_level=0)
            ready, pending = self.constraint_handler.get_feasible_candidates(root)
            forced = self._get_forced_followup_monitoring_candidate(root, ready)
            if forced is not None:
                return self._expand_single_subtask(root, forced, pending, ready)

            # Only predecessor-complete tasks may dispatch or become a wait target.
            completed = {entry.subtask.name for entry in init_state.completed_entries}
            order = {sub.name: index for index, sub in enumerate(init_state.remaining_subtasks)}
            ranked = []
            for is_ready, candidates in ((True, ready), (False, pending)):
                for c in candidates:
                    name = c.subtask.name
                    if name in init_state.constraints and not completed.issuperset(init_state.constraints.predecessors(name)):
                        continue
                    if not is_ready and self._get_candidate_target_start_time(c) is None:
                        continue
                    actions = c.subtask.execution.primitive_actions
                    info = self.action_handler.get_actions_info(root, actions)
                    if not info or not info.success:
                        continue
                    deadline = edf_deadline(c.subtask, init_state, c.estimated_first_nav_duration, info.cumulative_time)
                    ranked.append((deadline, order[name], c, is_ready))
            for _, _, c, is_ready in sorted(ranked, key=lambda row: row[:2]):
                if is_ready and self._can_candidate_start_interaction_now(root, c):
                    child = self._expand_single_subtask(root, c, pending, ready)
                else:
                    child = self._expand_single_wait(root, c, pending, ready)
                if child is not None:
                    return child
            return None
        finally:
            self._end_search_session()
