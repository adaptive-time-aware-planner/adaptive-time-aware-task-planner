"""Relaxed-initial-window RCP EXPERIMENT variant tests (real CLARK/RAO* + PARIS/Gurobi).

Variant: unobserved process edges are planned with +/-120 s (= 3*sqrt(1600)); each edge
reverts to the original +/-12.5 s after ITS OWN first successful posterior update (the
shared agent writes ``ObservedElapsedInterval`` on that original edge).  First-monitor
dispatch gate: an unobserved target is never dispatched before the shared monitor.
Strict RCP (no flag) is unchanged; tests/test_rcp.py covers it.
"""
import itertools
import math
import unittest
from types import SimpleNamespace as NS

import networkx as nx
from scipy.stats import norm

from src.baselines.rcp.converter import ConversionProblem, Rollout, TemporalEdge, convert
from src.baselines.rcp import planner as P
from src.baselines.rcp import scheduler as S
from src.models.dataclass import Candidate, SimulationNode
from src.utils.config import constants

HW = 120.0
TOL = 12.5


def fixed_rollout(durations, nav=None):
    nav = nav or {}

    def rollout(state, name):
        return Rollout(float(durations[name]), float(nav.get(name, 0.0)), state)
    return rollout


def window_constraints(conv):
    """(latent name, lb, ub) of every encoded latent->interaction RMPyL constraint."""
    out = []
    for tc in conv.prog.temporal_constraints:
        if tc.start.name.startswith('latent') and tc.type == 'controllable':
            out.append((tc.start.name, tc.lb, tc.ub))
    return out


def entry(name, start, end, typ='Interaction'):
    return NS(subtask=NS(name=name, subtask_type=typ), schedule_start_time=start,
              schedule_end_time=end, schedule_nav_time=0.0)


def two_process_graph(obs_a=False, obs_b=False, attempted_a=False):
    g = nx.DiGraph()
    ia = {'Interval': 100.0, 'Variance': 1600.0, 'IsCritical': True}
    ib = {'Interval': 140.0, 'Variance': 1600.0, 'IsCritical': True}
    if obs_a:
        ia.update(Interval=101.0, Variance=2.5, ObservedElapsedInterval=48.7)
    if obs_b:
        ib.update(Interval=99.0, Variance=2.0, ObservedElapsedInterval=88.7)
    g.add_edge('onA', 'offA', info=ia)
    g.add_edge('onB', 'offB', info=ib)
    if attempted_a:
        # Monitor executed but the posterior update failed: monitor bookkeeping edges only,
        # the ORIGINAL edge has no ObservedElapsedInterval.
        g.add_edge('onA', 'Monitoring for offA_1', info={'Interval': 48.7, 'IsCritical': True})
    return g


def state_for(g, now, completed, remaining):
    return NS(constraints=g, remaining_subtasks=[NS(name=n) for n in remaining],
              completed_entries=[entry('Init', 0, 0)] + completed, current_time=now)


class PerProcessWindows(unittest.TestCase):
    def windows(self, g, hw=HW):
        st = state_for(g, 10.0, [entry('onA', 0, 5), entry('onB', 5, 10)], ['offA', 'offB'])
        prob, _ = S.build_problem(st, hw)
        return {(e.source, e.target): (e.tolerance, e.observed) for e in prob.edges}, prob

    def test_two_independent_edges_before_after_a_after_b(self):
        w, _ = self.windows(two_process_graph())
        self.assertEqual(w, {('onA', 'offA'): (HW, False), ('onB', 'offB'): (HW, False)})
        w, _ = self.windows(two_process_graph(obs_a=True))
        self.assertEqual(w, {('onA', 'offA'): (None, True), ('onB', 'offB'): (HW, False)})
        w, prob = self.windows(two_process_graph(obs_a=True, obs_b=True))
        self.assertEqual(w, {('onA', 'offA'): (None, True), ('onB', 'offB'): (None, True)})
        self.assertEqual(prob.tolerance, TOL)
        pw = S.planning_windows(prob)
        self.assertTrue(all(x['planning_halfwindow'] == TOL and not x['relaxed'] for x in pw))

    def test_observing_b_only_keeps_a_relaxed(self):
        w, _ = self.windows(two_process_graph(obs_b=True))
        self.assertEqual(w, {('onA', 'offA'): (HW, False), ('onB', 'offB'): (None, True)})

    def test_attempted_unsuccessful_observation_does_not_narrow(self):
        g = two_process_graph(attempted_a=True)
        st = state_for(g, 60.0, [entry('onA', 0, 5), entry('onB', 5, 10),
                                 entry('Monitoring for offA_1', 53.7, 59.6, 'Monitor')],
                       ['offA', 'offB'])
        prob, skipped = S.build_problem(st, HW)
        w = {(e.source, e.target): e.tolerance for e in prob.edges}
        self.assertEqual(w, {('onA', 'offA'): HW, ('onB', 'offB'): HW})
        self.assertEqual(skipped['past'], 1)        # bookkeeping edge into the finished monitor

    def test_strict_default_has_no_per_edge_tolerance(self):
        w, prob = self.windows(two_process_graph(), hw=None)
        self.assertEqual(w, {('onA', 'offA'): (None, None), ('onB', 'offB'): (None, None)})


class EncodedConstraints(unittest.TestCase):
    def test_initial_120_vs_final_12p5_in_rmpyl(self):
        edges = [TemporalEdge('onA', 'offA', 'process', 100.0, 1600.0, tolerance=HW, observed=False),
                 TemporalEdge('onB', 'offB', 'process', 101.0, 2.5, observed=True)]
        prob = ConversionProblem(now=10.0, remaining=('offA', 'offB'),
                                 predecessors={'offA': frozenset({'onA'}), 'offB': frozenset({'onB'})},
                                 completed_end={'onA': 0.0, 'onB': 5.0}, edges=edges)
        conv = convert(prob, fixed_rollout({'offA': 5, 'offB': 5}), None)
        wc = window_constraints(conv)
        a = {(lb, ub) for name, lb, ub in wc if 'onA->offA' in name}
        b = {(lb, ub) for name, lb, ub in wc if 'onB->offB' in name}
        self.assertEqual(a, {(-HW, HW)})
        self.assertEqual(b, {(-TOL, TOL)})
        self.assertEqual(conv.stats['process_window_bounds']['onA->offA']['ub'], HW)
        self.assertEqual(conv.stats['process_window_bounds']['onB->offB']['ub'], TOL)
        # strict conversion of the same edges (no tolerance) -> all 12.5
        strict = [TemporalEdge(e.source, e.target, e.kind, e.mean, e.variance) for e in edges]
        conv2 = convert(ConversionProblem(prob.now, prob.remaining, prob.predecessors,
                                          prob.completed_end, strict),
                        fixed_rollout({'offA': 5, 'offB': 5}), None)
        self.assertEqual({(lb, ub) for _, lb, ub in window_constraints(conv2)}, {(-TOL, TOL)})

    def test_relaxed_prior_feasible_and_early_stop_before_trigger(self):
        """Inspection: with +/-120 PARIS may stop the process BEFORE the shared monitor."""
        prob = ConversionProblem(now=5.0, remaining=('off',), predecessors={'off': frozenset({'on'})},
                                 completed_end={'on': 5.0},
                                 edges=[TemporalEdge('on', 'off', 'process', 100.0, 1600.0, tolerance=HW)])
        conv = convert(prob, fixed_rollout({'off': 5}), None)
        plan = P.plan(conv, cc=0.1, now=5.0, time_limit=60)
        self.assertLessEqual(plan.schedule_risk_bound, 0.1 + 1e-7)
        trigger = 5.0 + 100.0 + 40.0 * norm.ppf(0.1)      # shared trigger formula (48.7 after source)
        # The relaxed plan stops the process outside the ORIGINAL window and before a shared
        # monitor started at the trigger could even finish => without a gate the target could
        # terminate before its first observation.
        self.assertLess(plan.interactions['off'] - 5.0, 100.0 - TOL)
        self.assertLess(plan.interactions['off'], trigger + constants.MONITORING_DURATION)
        print('INSPECT relaxed stop at source+%.2f s; shared trigger source+%.2f s'
              % (plan.interactions['off'] - 5.0, trigger - 5.0))
        # the same prior with the original window is infeasible (strict no_plan)
        conv_s = convert(ConversionProblem(5.0, ('off',), {'off': frozenset({'on'})}, {'on': 5.0},
                                           [TemporalEdge('on', 'off', 'process', 100.0, 1600.0)]),
                         fixed_rollout({'off': 5}), None)
        with self.assertRaises(P.NoPlan):
            P.plan(conv_s, cc=0.1, now=5.0, time_limit=60)

    def test_invalid_tolerances_rejected(self):
        from src.baselines.rcp.converter import UnsupportedModel
        bad = ConversionProblem(0.0, ('b',), {'b': frozenset({'a'})}, {'a': 0.0},
                                [TemporalEdge('a', 'b', 'consecutive', tolerance=HW)])
        with self.assertRaises(UnsupportedModel):
            convert(bad, fixed_rollout({'b': 1}), None)
        with self.assertRaises(ValueError):
            S.MonitoredRCPScheduler.__init__(object.__new__(S.MonitoredRCPScheduler),
                                             rcp_initial_halfwindow=5.0)


# ---------------- gate: real build_problem/convert/CLARK/PARIS, stubbed shared expansions --------
def make_sched(hw=HW, triggers=None):
    s = object.__new__(S.MonitoredRCPScheduler)
    s.rcp_risk_budget, s.rcp_time_limit = 0.1, 60.0
    s.rcp_max_tree_nodes, s.rcp_max_user_constraints = 2000, 20000
    s.rcp_diagnostics, s.last_rcp_record, s.planning_calls = None, None, 0
    s.rcp_initial_halfwindow, s.gate_events, s._gate_attempts = hw, [], {}
    s._counter = itertools.count()
    s._begin_search_session = lambda: None
    s._end_search_session = lambda: None
    s._get_forced_followup_monitoring_candidate = lambda root, ready: None
    s._rollout_fn = lambda root: fixed_rollout({'off': 5.0})
    s._shared_triggers = lambda root, target: list(triggers or [])
    s.calls = []
    return s


SHARED_DUE = 105.0              # source end 5 + prior mean 100 (shared logical start)
TRIG = 5.0 + 100.0 + 40.0 * norm.ppf(0.1)


def gate_state(now, observed=False, mean=100.0, var=1600.0):
    g = nx.DiGraph()
    info = {'Interval': mean, 'Variance': var, 'IsCritical': True}
    if observed:
        info['ObservedElapsedInterval'] = TRIG + 5.9 - 5.0
    g.add_edge('on', 'off', info=info)
    st = NS(constraints=g, remaining_subtasks=[NS(name='off')],
            completed_entries=[entry('Init', 0, 0), entry('on', 0, 5)], current_time=now,
            subtask=NS(name='on', subtask_type='Interaction'))
    shared = Candidate(subtask=NS(name='off'), is_critical=True,
                       logical_interaction_start_time=SHARED_DUE,
                       actual_interaction_start_time=SHARED_DUE)
    return st, shared


def child_node(st, name, typ, start, end):
    new = NS(constraints=st.constraints, remaining_subtasks=st.remaining_subtasks,
             completed_entries=st.completed_entries + [entry(name, start, end, typ)],
             current_time=end, subtask=NS(name=name, subtask_type=typ))
    return SimulationNode(0.0, 1, 99, None, new, 0)


def wire(s, st, shared, wait_child=None, action_child=None):
    s.constraint_handler = NS(get_feasible_candidates=lambda root: ([], [shared]))

    def wait(root, cand, pending, ready):
        s.calls.append(('wait', cand))
        return wait_child(root.state) if wait_child else None

    def action(root, cand, pending, ready):
        s.calls.append(('action', cand))
        return action_child(root.state) if action_child else None
    s._expand_single_wait = wait
    s._expand_single_subtask = action


class FirstMonitorGate(unittest.TestCase):
    TRIGGERS = [dict(trigger=TRIG, due=SHARED_DUE, variance=1600.0)]

    def test_before_trigger_target_cannot_finish_and_shared_wait_monitors(self):
        s = make_sched(triggers=self.TRIGGERS)
        st, shared = gate_state(5.0)
        mon = lambda rs: child_node(rs, 'Monitoring for off_1', 'Monitor', TRIG, TRIG + 5.9)
        wire(s, st, shared, wait_child=mon,
             action_child=lambda rs: child_node(rs, 'off', 'Interaction', 5, 10))
        child = s._simulate_search(st)
        rec = s.last_rcp_record
        self.assertEqual([c[0] for c in s.calls], ['wait'])              # no action dispatch at all
        self.assertIs(s.calls[0][1], shared)                              # UNMODIFIED shared candidate
        self.assertEqual(rec['dispatch_kind'], 'gate_wait')
        self.assertEqual(rec['plan_status'], 'discarded_by_gate')
        self.assertLess(rec['plan']['interactions']['off'], TRIG + constants.MONITORING_DURATION)
        self.assertTrue(rec['gate']['monitor_inserted'])
        self.assertEqual(child.state.subtask.subtask_type, 'Monitor')
        self.assertEqual(rec['planning_windows'][0]['planning_halfwindow'], HW)
        self.assertFalse(rec['planning_windows'][0]['observed'])

    def test_post_trigger_unobserved_completion_is_blocked(self):
        s = make_sched(triggers=self.TRIGGERS)
        st, shared = gate_state(TRIG + 6.0)        # past the trigger and past the relaxed stop time
        wire(s, st, shared,
             action_child=lambda rs: child_node(rs, 'off', 'Interaction', rs.current_time, rs.current_time + 5))
        child = s._simulate_search(st)
        rec = s.last_rcp_record
        self.assertEqual(rec['dispatch_kind'], 'action')
        self.assertIsNone(child)
        self.assertEqual(rec['outcome'], 'monitor_gate_failure')
        self.assertEqual(rec['gate']['reason'], 'target_would_complete_unobserved')

    def test_post_trigger_shared_monitor_split_passes(self):
        s = make_sched(triggers=self.TRIGGERS)
        st, shared = gate_state(TRIG + 6.0)
        mon = lambda rs: child_node(rs, 'Monitoring for off_1', 'Monitor', rs.current_time, rs.current_time + 5.9)
        wire(s, st, shared, wait_child=mon, action_child=mon)
        child = s._simulate_search(st)
        self.assertIsNotNone(child)
        self.assertEqual(s.last_rcp_record['gate']['reason'], 'post_trigger_shared_dispatch')

    def test_after_observation_no_gate_no_stale_plan_12p5(self):
        s = make_sched(triggers=self.TRIGGERS)
        now = TRIG + 5.9
        st, shared = gate_state(now, observed=True, mean=100.0, var=2.6)
        wire(s, st, shared, wait_child=lambda rs: child_node(rs, 'Wait for off', 'WAIT', now, 92.5),
             action_child=lambda rs: child_node(rs, 'off', 'Interaction', rs.current_time, rs.current_time + 5))
        s._simulate_search(st)
        rec = s.last_rcp_record
        self.assertIsNone(rec['gate'])
        self.assertEqual(rec['planning_windows'][0]['planning_halfwindow'], TOL)
        self.assertTrue(rec['planning_windows'][0]['observed'])
        self.assertEqual(rec['conversion']['process_window_bounds']['on->off']['ub'], TOL)
        gap = rec['plan']['interactions']['off'] - 5.0
        self.assertTrue(100 - TOL - 1e-6 <= gap <= 100 + TOL + 1e-6, gap)    # fresh narrowed plan
        self.assertEqual(s.calls[0][1].logical_interaction_start_time, rec['plan']['interactions']['off'])

    def test_gate_attempts_bounded_and_progress_required(self):
        s = make_sched(triggers=self.TRIGGERS)
        st, shared = gate_state(5.0)
        wire(s, st, shared, wait_child=lambda rs: child_node(rs, 'Wait for off', 'WAIT', 5.0, 20.0))
        for _ in range(S.GATE_MAX_ATTEMPTS):
            self.assertIsNotNone(s._simulate_search(st))
        self.assertIsNone(s._simulate_search(st))
        self.assertEqual(s.last_rcp_record['gate']['reason'], 'gate_attempts_exhausted')
        s2 = make_sched(triggers=self.TRIGGERS)
        wire(s2, st, shared, wait_child=lambda rs: child_node(rs, 'Wait for off', 'WAIT', 5.0, 5.0))
        self.assertIsNone(s2._simulate_search(st))
        self.assertEqual(s2.last_rcp_record['gate']['reason'], 'gate_step_without_progress')

    def test_no_shared_obligation_fails_closed(self):
        s = make_sched(triggers=[])
        st, shared = gate_state(5.0)
        wire(s, st, shared)
        self.assertIsNone(s._simulate_search(st))
        self.assertEqual(s.last_rcp_record['outcome'], 'monitor_gate_failure')
        self.assertEqual(s.calls, [])

    def test_strict_default_unchanged_no_plan(self):
        s = make_sched(hw=None, triggers=self.TRIGGERS)
        st, shared = gate_state(5.0)
        wire(s, st, shared)
        self.assertIsNone(s._simulate_search(st))
        rec = s.last_rcp_record
        self.assertEqual(rec['outcome'], 'no_plan')
        self.assertNotIn('planning_windows', rec)
        self.assertNotIn('variant', rec)


class EvaluationConstants(unittest.TestCase):
    def test_original_constants(self):
        self.assertEqual(constants.TIMING_TOLERANCE_ABS, 12.5)
        self.assertEqual(constants.TSR_EVAL_TOLERANCE_ABS, 12.5)
        self.assertEqual(constants.CONSECUTIVE_TASK_WAIT_TOLERANCE, 2.0)
        self.assertAlmostEqual(constants.MONITORING_DURATION, 5.9)

    def test_no_ground_truth_access(self):
        import inspect
        for mod in (S, P):
            src = inspect.getsource(mod).lower()
            self.assertNotIn('ground_truth', src)
            self.assertNotIn('gt_interval', src)


if __name__ == '__main__':
    unittest.main(verbosity=2)
