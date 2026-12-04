"""RCP converter/planner tests with the real CLARK (RAO*) + PARIS (Gurobi) stack.

Renderer free.  PYTHONPATH must contain the clark runtime (rao, rmpyl, pytemporal,
clark_repo), the restricted gurobipy install and the research source.
"""
import inspect
import math
import unittest

from scipy.stats import norm

from src.baselines.rcp.converter import (ConversionProblem, ResourceLimit, Rollout,
                                         TemporalEdge, convert)
from src.baselines.rcp import planner as P

DUR = {}


def fixed_rollout(durations, nav=None):
    nav = nav or {}

    def rollout(state, name):
        if durations[name] is None:
            return None
        return Rollout(float(durations[name]), float(nav.get(name, 0.0)), state)
    return rollout


def problem(remaining, preds, edges, now=0.0, completed=None):
    return ConversionProblem(now=now, remaining=tuple(remaining),
                             predecessors={k: frozenset(v) for k, v in preds.items()},
                             completed_end=dict(completed or {}), edges=list(edges))


def solve(prob, durations, nav=None, cc=0.1, limit=60, **kw):
    conv = convert(prob, fixed_rollout(durations, nav), None, **kw)
    return conv, P.plan(conv, cc=cc, now=prob.now, time_limit=limit)


HEAT = [TemporalEdge('on', 'off', 'process', 100.0, 4.0)]


class ConverterStructure(unittest.TestCase):
    def test_all_legal_orders_enumerated_eagerly(self):
        prob = problem(['wash', 'on', 'off'], {'off': {'on'}}, HEAT)
        conv = convert(prob, fixed_rollout({'wash': 30, 'on': 5, 'off': 5}), None)
        self.assertEqual(conv.stats['leaves'], 3)          # wash-on-off, on-wash-off, on-off-wash
        self.assertEqual(conv.stats['tree_nodes'], 8)
        self.assertEqual(conv.stats['constraint_counts']['process'], 2)   # one latent per 'on' instance
        self.assertEqual(conv.stats['constraint_counts']['window'], 3)    # one per descendant 'off'
        self.assertGreater(conv.stats['conversion_seconds'], 0)

    def test_resource_guard_raises_not_truncates(self):
        names = ['a%d' % i for i in range(6)]
        prob = problem(names, {}, [])
        with self.assertRaises(ResourceLimit) as ctx:
            convert(prob, fixed_rollout({n: 1 for n in names}), None, max_tree_nodes=50)
        self.assertGreater(ctx.exception.stats['tree_nodes'], 50)


class HeatWash(unittest.TestCase):
    def test_narrow_posterior_feasible_parallel_process(self):
        prob = problem(['wash', 'on', 'off'], {'off': {'on'}}, HEAT)
        conv, plan = solve(prob, {'wash': 30, 'on': 5, 'off': 5})
        self.assertLessEqual(plan.schedule_risk_bound, 0.1 + 1e-7)
        self.assertLessEqual(plan.clark_exec_risk, 0.1 + 1e-9)
        self.assertTrue(math.isfinite(plan.clark_value))
        self.assertEqual(sorted(plan.order), ['off', 'on', 'wash'])
        self.assertLess(plan.order.index('on'), plan.order.index('off'))
        # Natural-ready window relative to the source END; process does not occupy robot.
        gap = plan.interactions['off'] - plan.ends['on']
        self.assertTrue(100 - 12.5 - 1e-6 <= gap <= 100 + 12.5 + 1e-6, gap)
        # Serialized robot timeline.
        t = 0.0
        for n in plan.order:
            self.assertGreaterEqual(plan.starts[n], t - 1e-6)
            t = plan.ends[n]

    def test_rejects_infeasible_first_branch_and_backtracks(self):
        # DFS meets on->wash(150)->off first: wash blocks the robot during the window.
        prob = problem(['on', 'wash', 'off'], {'off': {'on'}}, HEAT)
        conv, plan = solve(prob, {'wash': 150, 'on': 5, 'off': 5})
        self.assertNotEqual(plan.order, ['on', 'wash', 'off'])
        self.assertLessEqual(plan.schedule_risk_bound, 0.1 + 1e-7)

    def test_broad_prior_strict_infeasible_and_upstream_flag_insufficient(self):
        prob = problem(['wash', 'on', 'off'], {'off': {'on'}},
                       [TemporalEdge('on', 'off', 'process', 100.0, 1600.0)])
        conv = convert(prob, fixed_rollout({'wash': 30, 'on': 5, 'off': 5}), None)
        success, result, diag = P.run_clark(conv, 0.1, 60)
        self.assertTrue(success)                                # upstream boolean says success...
        self.assertFalse(math.isfinite(result['explicit'].root.value))   # ...but value is -inf
        with self.assertRaises(P.NoPlan):
            P.validate_policy(conv, success, result, 0.1)
        with self.assertRaises(P.NoPlan):
            P.plan(conv, cc=0.1, now=0.0, time_limit=60)
        # Analytic: best possible window probability for sigma=40, +/-12.5.
        best = norm.cdf(12.5 / 40) - norm.cdf(-12.5 / 40)
        self.assertGreater(1 - best, 0.75)

    def test_posterior_mean_shifts_schedule(self):
        a = solve(problem(['on', 'off'], {'off': {'on'}}, HEAT), {'on': 5, 'off': 5})[1]
        b = solve(problem(['on', 'off'], {'off': {'on'}},
                          [TemporalEdge('on', 'off', 'process', 140.0, 4.0)]), {'on': 5, 'off': 5})[1]
        self.assertAlmostEqual(b.interactions['off'] - a.interactions['off'], 40.0, delta=1.0)

    def test_posterior_variance_changes_feasibility(self):
        ok = solve(problem(['on', 'off'], {'off': {'on'}},
                           [TemporalEdge('on', 'off', 'process', 100.0, 25.0)]), {'on': 5, 'off': 5})[1]
        self.assertLessEqual(ok.schedule_risk_bound, 0.1 + 1e-7)
        conv = convert(problem(['on', 'off'], {'off': {'on'}},
                               [TemporalEdge('on', 'off', 'process', 100.0, 400.0)]),
                       fixed_rollout({'on': 5, 'off': 5}), None)
        with self.assertRaises(P.NoPlan):
            P.plan(conv, cc=0.1, now=0.0, time_limit=60)

    def test_immutable_past_anchor_and_navigation_alignment(self):
        prob = problem(['off', 'wash'], {'off': {'on'}}, HEAT, now=50.0, completed={'on': 10.0})
        conv, plan = solve(prob, {'wash': 20, 'off': 5}, nav={'off': 3.0, 'wash': 2.0})
        self.assertGreaterEqual(min(plan.starts.values()), 50.0 - 1e-6)
        self.assertTrue(97.5 - 1e-6 <= plan.interactions['off'] <= 122.5 + 1e-6)
        self.assertAlmostEqual(plan.interactions['off'] - plan.starts['off'], 3.0, places=4)
        self.assertAlmostEqual(plan.interactions['wash'] - plan.starts['wash'], 2.0, places=4)

    def test_two_processes_two_orders(self):
        edges = [TemporalEdge('on1', 'off1', 'process', 60.0, 4.0),
                 TemporalEdge('on2', 'off2', 'process', 90.0, 4.0)]
        prob = problem(['on1', 'off1', 'on2', 'off2'], {'off1': {'on1'}, 'off2': {'on2'}}, edges)
        conv, plan = solve(prob, {'on1': 10, 'off1': 10, 'on2': 10, 'off2': 10})
        self.assertEqual(conv.stats['leaves'], 6)
        for s, t, m in (('on1', 'off1', 60), ('on2', 'off2', 90)):
            gap = plan.interactions[t] - plan.ends[s]
            self.assertTrue(m - 12.5 - 1e-6 <= gap <= m + 12.5 + 1e-6)

    def test_consecutive_edge(self):
        prob = problem(['a', 'b', 'c'], {'b': {'a'}}, [TemporalEdge('a', 'b', 'consecutive')])
        conv, plan = solve(prob, {'a': 5, 'b': 5, 'c': 5})
        self.assertLessEqual(plan.starts['b'] - plan.ends['a'], 2.0 + 1e-6)

    def test_timeout_raises_without_partial_policy(self):
        names = ['x%d' % i for i in range(5)]
        edges = [TemporalEdge('x0', 'x4', 'process', 100.0, 1600.0)]
        prob = problem(names, {'x4': {'x0'}}, edges)
        conv = convert(prob, fixed_rollout({n: 5 for n in names}), None)
        with self.assertRaises(P.PlanningTimeout):
            P.plan(conv, cc=0.1, now=0.0, time_limit=0.05)


class Concurrency(unittest.TestCase):
    def test_forced_on_wash_off_overlaps_natural_interval(self):
        # Fixture only: precedence forces on -> wash -> off (production planner is not fixed-order).
        prob = problem(['on', 'wash', 'off'], {'wash': {'on'}, 'off': {'on', 'wash'}}, HEAT)
        conv, plan = solve(prob, {'wash': 30, 'on': 5, 'off': 5})
        self.assertEqual(plan.order, ['on', 'wash', 'off'])
        self.assertEqual(conv.stats['leaves'], 1)
        # Wash runs entirely while the exogenous process is still running (it ends near +100).
        self.assertGreaterEqual(plan.starts['wash'], plan.ends['on'] - 1e-6)
        self.assertLess(plan.ends['wash'], plan.ends['on'] + 100 - 12.5)
        proc = plan.process_risks[0]
        self.assertLess(plan.ends['wash'] - plan.ends['on'], proc['lb'])   # before squeezed earliest ready


class Dispatch(unittest.TestCase):
    def test_short_gap_is_exact_short_wait_not_early_action(self):
        from src.baselines.rcp.scheduler import dispatch_kind
        base = problem(['off'], {'off': {'on'}}, [TemporalEdge('on', 'off', 'process', 100.0, 9.0)],
                       now=0.0, completed={'on': 0.0})
        i0 = solve(base, {'off': 5})[1].starts['off']
        now = i0 - 0.5
        p = solve(problem(['off'], {'off': {'on'}}, [TemporalEdge('on', 'off', 'process', 100.0, 9.0)],
                          now=now, completed={'on': 0.0}), {'off': 5})[1]
        self.assertAlmostEqual(p.starts['off'] - now, 0.5, places=3)
        self.assertEqual(dispatch_kind(p.starts['off'], now, 1.0), 'short_wait')
        self.assertEqual(dispatch_kind(now, now, 1.0), 'action')
        self.assertEqual(dispatch_kind(now + 30, now, 1.0), 'wait')
        with self.assertRaises(ValueError):
            dispatch_kind(now - 1, now, 1.0)

    def test_validate_dispatch(self):
        from types import SimpleNamespace as NS
        from src.baselines.rcp.scheduler import validate_dispatch

        def child(name, typ, s, e, nav=0.0):
            entry = NS(schedule_start_time=s, schedule_end_time=e, schedule_nav_time=nav)
            return NS(state=NS(subtask=NS(name=name, subtask_type=typ), completed_entries=[entry]))
        self.assertTrue(validate_dispatch('action', child('a', 'Interaction', 10, 20, 2), 10, 10, 12, 'a')['ok'])
        self.assertFalse(validate_dispatch('action', child('a', 'Interaction', 10, 20, 2), 10, 10.5, 12.5, 'a')['ok'])
        self.assertFalse(validate_dispatch('action', child('b', 'Interaction', 10, 20), 10, 10, 10, 'a')['ok'])
        self.assertTrue(validate_dispatch('short_wait', child('Wait for a', 'WAIT', 10, 10.5), 10, 10.5, 10.5, 'a')['ok'])
        self.assertTrue(validate_dispatch('wait', child('Wait for a', 'WAIT', 10, 40), 10, 35, 40, 'a')['ok'])
        self.assertFalse(validate_dispatch('wait', child('Wait for a', 'WAIT', 10, 45), 10, 35, 40, 'a')['ok'])
        r = validate_dispatch('action', child('Monitoring for a_1', 'Monitor', 10, 15.9), 10, 10, 10, 'a')
        self.assertEqual((r['ok'], r['reason']), (True, 'monitoring_interruption'))


class SchedulerGuards(unittest.TestCase):
    def test_forbidden_heuristic(self):
        from src.baselines.rcp.scheduler import ForbiddenHeuristic
        with self.assertRaises(RuntimeError):
            ForbiddenHeuristic().calc_heuristic
        with self.assertRaises(RuntimeError):
            ForbiddenHeuristic().check_future_conflict

    def test_no_ground_truth_access_in_planner_code(self):
        from src.baselines.rcp import scheduler, converter, planner
        for mod in (scheduler, converter, planner):
            src = inspect.getsource(mod).lower()
            self.assertNotIn('ground_truth', src)
            self.assertNotIn('gt_interval', src)

    def test_build_problem_posterior_residual_and_past(self):
        import networkx as nx
        from types import SimpleNamespace
        from src.baselines.rcp.scheduler import build_problem
        g = nx.DiGraph()
        g.add_edge('prep', 'on', info={'Interval': 0, 'IsCritical': True, 'Variance': 1600})
        g.add_edge('on', 'off', info={'Interval': 104.0, 'Variance': 30.0, 'IsCritical': True,
                                      'ObservedElapsedInterval': 60})
        g.add_edge('Monitoring for off_1', 'off', info={'Interval': 40.0, 'Variance': 30.0,
                                                        'IsCritical': True, 'IsMonitoringResidual': True})
        g.add_edge('on', 'Monitoring for off_1', info={'Interval': 60.0, 'IsCritical': True})
        entry = lambda n, t: SimpleNamespace(subtask=SimpleNamespace(name=n), schedule_end_time=t)
        state = SimpleNamespace(constraints=g, remaining_subtasks=[SimpleNamespace(name='off')],
                                completed_entries=[entry('Init', 0.0), entry('prep', 5.0), entry('on', 10.0),
                                                   entry('Monitoring for off_1', 76.0)],
                                current_time=76.0)
        prob, skipped = build_problem(state)
        self.assertEqual(len(prob.edges), 1)
        e = prob.edges[0]
        self.assertEqual((e.source, e.kind, e.mean, e.variance), ('on', 'process', 104.0, 30.0))
        self.assertEqual(skipped['monitor_bookkeeping'], 1)
        self.assertEqual(prob.completed_end['on'], 10.0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
