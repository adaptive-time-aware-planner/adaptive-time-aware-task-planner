import itertools
import unittest
from types import SimpleNamespace

import networkx as nx

from src.baselines.cpm_monitor import MonitoredCPMScheduler, legacy_path_order, longest_fitting
from src.models.dataclass import Candidate, CompletedEntry, SchedulerState, ActionResult


class Task:
    def __init__(self, name, kind="Normal"):
        self.name = name
        self.task_name = name
        self.subtask_type = kind
        self.execution = SimpleNamespace(primitive_actions=["NAVIGATE_TO " + name, "DO " + name])


class Actions:
    def __init__(self, durations, return_nav=10):
        self.durations = durations
        self.return_nav = return_nav

    def get_actions_info(self, node, actions):
        target = actions[-1].split(" ", 1)[1]
        nav = self.return_nav if target == "B" and node.state.scene_positions.get("location", "").startswith("F") else 0
        duration = nav if len(actions) == 1 else self.durations.get(target, 1) + nav
        return ActionResult("", "", duration, duration, {"location": target}, None, True, nav)


class Candidates:
    def get_feasible_candidates(self, node):
        state = node.state
        ends = {e.subtask.name: e.schedule_end_time for e in state.completed_entries}
        ready, pending = [], []
        for sub in state.remaining_subtasks:
            preds = list(state.constraints.predecessors(sub.name)) if sub.name in state.constraints else []
            if not set(preds).issubset(ends):
                continue
            target = max([ends[p] + state.constraints[p][sub.name]["info"]["Interval"] for p in preds] or [state.current_time])
            c = Candidate(sub, bool(preds), target, target, 0)
            (ready if target <= state.current_time else pending).append(c)
        return ready, pending


class Harness(MonitoredCPMScheduler):
    def __init__(self, durations, return_nav=10):
        self._counter = itertools.count()
        self.action_handler = Actions(durations, return_nav)
        self.constraint_handler = Candidates()

    def _begin_search_session(self): pass
    def _end_search_session(self): pass
    def _get_forced_followup_monitoring_candidate(self, root, ready): return None
    def _can_candidate_start_interaction_now(self, root, candidate):
        return candidate.logical_interaction_start_time <= root.state.current_time
    def _expand_single_subtask(self, root, candidate, pending, ready):
        return ("ACTION", candidate.subtask.name)
    def _expand_single_wait(self, root, candidate, pending, ready):
        return ("WAIT", candidate.subtask.name)


def graph(*edges):
    g = nx.DiGraph()
    for a, b, interval in edges:
        g.add_edge(a, b, info={"Interval": interval, "IsCritical": True})
    return g


def state(tasks, g, now=0, completed=()):
    return SchedulerState(None, list(completed), tasks, g, now, {}, None)


def finish(st, name, end, location=None):
    sub = next(s for s in st.remaining_subtasks if s.name == name)
    return st._replace(current_time=end, remaining_subtasks=[s for s in st.remaining_subtasks if s.name != name],
                       completed_entries=st.completed_entries + [CompletedEntry(sub, st.current_time, end)],
                       scene_positions={"location": location or name})


class CPMMonitoringTests(unittest.TestCase):
    def test_same_legacy_path_enumeration_and_no_standard_longest_path(self):
        g = graph(("A", "B", 10), ("C", "D", 1000))
        self.assertEqual(legacy_path_order(g), ("A", "B", "C", "D"))

    def test_longest_fit_includes_return_navigation_and_stable_ties(self):
        self.assertEqual(longest_fitting([("too_long", 95, 10), ("first", 60, 10), ("tie", 60, 0)], 100), "first")

    def test_original_cpm_function_selects_same_reference_sequence(self):
        from src.baselines.cpm import get_final_entries
        tasks = [Task(n) for n in ("A", "B", "C", "D", "F1", "F2", "F3")]
        actions = Actions({"A": 1, "B": 1, "C": 1, "D": 1, "F1": 60, "F2": 40, "F3": 30})
        entries = get_final_entries([(tasks[0], 100, True), (tasks[1], None, None),
                                     (tasks[2], 0, True), (tasks[3], None, None)],
                                    tasks[4:], state(tasks, graph(("A", "B", 100), ("C", "D", 0))), actions)
        self.assertEqual([e.subtask.name for e in entries if e.subtask.name in {s.name for s in tasks}],
                         ["A", "F1", "F3", "B", "C", "D", "F2"])

    def test_legacy_no_monitor_sequence_and_other_chain_not_a_filler(self):
        tasks = [Task(n) for n in ("A", "B", "C", "D", "F1", "F2", "F3")]
        h = Harness({"A": 1, "B": 1, "C": 1, "D": 1, "F1": 60, "F2": 40, "F3": 30})
        st = state(tasks, graph(("A", "B", 100), ("C", "D", 0)))
        self.assertEqual(h._simulate_search(st), ("ACTION", "A"))
        st = finish(st, "A", 1)
        self.assertEqual(h._simulate_search(st), ("ACTION", "F1"))
        st = finish(st, "F1", 61)
        self.assertEqual(h._simulate_search(st), ("ACTION", "F3"))
        st = finish(st, "F3", 91)
        self.assertEqual(h._simulate_search(st), ("WAIT", "B"))
        st = st._replace(current_time=101)
        self.assertEqual(h._simulate_search(st), ("ACTION", "B"))
        st = finish(st, "B", 102)
        self.assertEqual(h._simulate_search(st), ("ACTION", "C"))
        st = finish(st, "C", 103)
        self.assertEqual(h._simulate_search(st), ("ACTION", "D"))
        st = finish(st, "D", 104)
        self.assertEqual(h._simulate_search(st), ("ACTION", "F2"))

    def test_elapsed_interval_not_restarted_after_filler(self):
        h = Harness({"F": 40}, return_nav=0)
        tasks = [Task(n) for n in ("A", "B", "F")];st = state(tasks, graph(("A", "B", 90)))
        h._remember_legacy_structure(st);st = finish(st, "A", 0)._replace(current_time=60)
        self.assertEqual(h._simulate_search(st), ("WAIT", "B"))

    def test_posterior_residual_anchor_and_no_double_elapsed_subtraction(self):
        h = Harness({"F": 18}, return_nav=0)
        tasks = [Task(n) for n in ("A", "B", "F")];st = state(tasks, graph(("A", "B", 100)))
        h._remember_legacy_structure(st);st = finish(st, "A", 0)
        mon = Task("Monitoring", "Monitor")
        st.constraints.remove_edge("A", "B")
        st.constraints.add_edge("Monitoring", "B", info={"Interval": 20, "IsCritical": True})
        st = st._replace(current_time=75, completed_entries=st.completed_entries + [CompletedEntry(mon, 65, 70)])
        # Target 70 + 20 = 90; only 15 left. An 18-second filler must not fit.
        self.assertEqual(h._simulate_search(st), ("WAIT", "B"))
        st.constraints["Monitoring"]["B"]["info"]["Interval"] = 30
        self.assertEqual(h._simulate_search(st), ("ACTION", "F"))

    def test_split_filler_keeps_lineage_and_monitor_is_committed(self):
        h = Harness({"REMAIN_F": 20}, return_nav=0)
        tasks = [Task(n) for n in ("A", "B", "F")];st = state(tasks, graph(("A", "B", 100)))
        h._remember_legacy_structure(st);st = finish(st, "A", 0)
        remain, mon = Task("REMAIN_F"), Task("Monitoring", "Monitor")
        st = st._replace(remaining_subtasks=[tasks[1], remain, mon], current_time=20)
        st.constraints.add_edge("Monitoring", "REMAIN_F", info={"Interval": 0, "IsCritical": False})
        self.assertEqual(h._simulate_search(st), ("ACTION", "Monitoring"))
        st = finish(st, "Monitoring", 25)
        self.assertEqual(h._simulate_search(st), ("ACTION", "REMAIN_F"))
        self.assertNotIn("F", h._cpm_linked)

    def test_expired_target_dispatches_not_new_full_interval(self):
        h = Harness({"F": 1}, return_nav=0)
        tasks = [Task(n) for n in ("A", "B", "F")];st = state(tasks, graph(("A", "B", 90)))
        h._remember_legacy_structure(st);st = finish(st, "A", 0)._replace(current_time=110)
        self.assertEqual(h._simulate_search(st), ("ACTION", "B"))

    def test_shared_nodes_are_not_duplicated(self):
        self.assertEqual(legacy_path_order(graph(("A", "B", 0), ("A", "C", 0), ("B", "D", 0), ("C", "D", 0))), ("A", "B", "D", "C"))


if __name__ == "__main__":
    unittest.main()
