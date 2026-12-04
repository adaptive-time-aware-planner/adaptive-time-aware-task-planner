"""RCP online scheduler: tDAG -> RMPyL -> original CLARK RAO* -> PARIS, with the shared
monitoring / posterior / dispatch machinery of the existing Scheduler.

At every existing decision boundary (each dispatched action, wait or monitor) the
ENTIRE remaining network is converted and solved again from the current posterior.
Only the first element of the selected order is committed, through the same
``_expand_single_subtask`` / ``_expand_single_wait`` paths used by the other
monitored baselines (monitoring timing, split, cost and Bayesian update are the
existing module's).  The beam heuristic is replaced by a guard object that raises
on any use, so it can never rank RCP candidates.  Ground truth is never read here.
"""
from __future__ import annotations

from dataclasses import replace
import json
import math
import time
from pathlib import Path

from src.core.scheduler import Scheduler
from src.models.dataclass import SimulationNode
from src.utils.config import constants
from .converter import (ConversionProblem, ResourceLimit, Rollout, TemporalEdge,
                        UnsupportedModel, convert)
from .planner import PlanningFailure, plan as rcp_plan


class ForbiddenHeuristic:
    """Any access means the beam heuristic leaked into RCP decisions."""

    def __getattr__(self, name):
        raise RuntimeError('RCP must not use the beam HeuristicManager (accessed %r)' % name)


MONITOR_PREFIX = 'Monitoring for'


def build_problem(state, initial_halfwindow=None):
    """Translate the CURRENT tDAG (posterior edges) into a ConversionProblem.

    ``initial_halfwindow`` (relaxed EXPERIMENT variant, default None = strict): a process
    edge whose ORIGINAL edge info has no ``ObservedElapsedInterval`` (written only by the
    shared agent after a successful posterior update of that very edge) is planned with
    +/-initial_halfwindow; every observed edge uses the original TIMING_TOLERANCE_ABS.
    The marker is per edge, so observing A never narrows an unobserved B.

    * Edges into completed targets are past and consume no future risk.
    * Edges touching a monitoring subtask (incl. residual bookkeeping) carry no domain
      timing; they keep only precedence.  The original source->target edge already
      holds the posterior anchored at the source end (never double counted).
    """
    graph = state.constraints
    remaining = tuple(s.name for s in state.remaining_subtasks)
    rem = set(remaining)
    completed = {}
    for e in state.completed_entries:
        if e.subtask.name == 'Init':
            continue
        if not math.isfinite(e.schedule_end_time):
            raise UnsupportedModel('completed entry without finite end: %s' % e.subtask.name)
        completed[e.subtask.name] = float(e.schedule_end_time)
    preds = {n: frozenset(graph.predecessors(n)) if n in graph else frozenset() for n in remaining}
    edges, skipped = [], dict(past=0, monitor_bookkeeping=0, precedence_only=0)
    for u, v, data in graph.edges(data=True):
        if v not in rem:
            skipped['past'] += 1
            continue
        info = data.get('info', {})
        if info.get('IsMonitoringResidual', False):
            originals = [d.get('info', {}) for src, _tgt, d in graph.in_edges(v, data=True)
                         if d.get('info', {}).get('IsCritical')
                         and not d.get('info', {}).get('IsMonitoringResidual', False)
                         and not _is_monitor(src)]
            if not originals:
                raise UnsupportedModel('monitoring residual without original interval into %s' % v)
            skipped['monitor_bookkeeping'] += 1
            continue
        if _is_monitor(u) or _is_monitor(v):
            skipped['monitor_bookkeeping'] += 1
            continue
        critical = bool(info.get('IsCritical', False))
        mean = float(info.get('Interval', 0.0))
        if critical:
            variance = float(info.get('Variance', constants.INIT_PRIOR_VARIANCE))
            if mean == 0 and 'ObservedElapsedInterval' not in info:
                edges.append(TemporalEdge(u, v, 'consecutive'))     # structural (0, True)
            elif mean <= 0:
                raise UnsupportedModel('observed posterior mean %.4g <= 0 on %s->%s' % (mean, u, v))
            elif variance > 0:
                if initial_halfwindow is None:
                    edges.append(TemporalEdge(u, v, 'process', mean, variance))
                else:
                    observed = 'ObservedElapsedInterval' in info
                    edges.append(TemporalEdge(u, v, 'process', mean, variance,
                                              tolerance=None if observed else float(initial_halfwindow),
                                              observed=observed))
            else:
                edges.append(TemporalEdge(u, v, 'deterministic_window', mean, 0.0))
        elif mean > 0:
            edges.append(TemporalEdge(u, v, 'min_separation', mean, 0.0))
        else:
            skipped['precedence_only'] += 1
    problem = ConversionProblem(now=float(state.current_time), remaining=remaining,
                                predecessors=preds, completed_end=completed, edges=edges,
                                tolerance=float(constants.TIMING_TOLERANCE_ABS),
                                consecutive_tolerance=float(constants.CONSECUTIVE_TASK_WAIT_TOLERANCE))
    return problem, skipped


def _is_monitor(name):
    return isinstance(name, str) and name.startswith(MONITOR_PREFIX)


DISPATCH_TOL = 1e-3


def dispatch_kind(start, now, min_shared_wait):
    """'action' only when the PARIS start is now (never earlier than certified);
    'short_wait' for 0 < start-now <= the shared dispatcher's minimum wait; else 'wait'."""
    gap = start - now
    if gap < -DISPATCH_TOL:
        raise ValueError('PARIS start %.4f precedes now %.4f' % (start, now))
    if gap <= DISPATCH_TOL:
        return 'action'
    return 'short_wait' if gap <= min_shared_wait else 'wait'


def validate_dispatch(kind, child, now, start, interaction, first):
    """Compare the shared expansion with the PARIS schedule (planner clock).

    Monitoring inserted by the shared module (pre-monitor / split / wait-monitor) is a
    documented interruption: the step ends at an existing boundary and RCP replans.
    """
    if child is None:
        return dict(ok=False, reason='no_child')
    st = child.state
    entry = st.completed_entries[-1]
    info = dict(subtask=st.subtask.name, subtask_type=st.subtask.subtask_type,
                entry_start=entry.schedule_start_time, entry_end=entry.schedule_end_time,
                entry_nav=entry.schedule_nav_time, planned_start=start, planned_interaction=interaction)
    if st.subtask.subtask_type == 'Monitor' or st.subtask.name.startswith('EARLY_'):
        return dict(info, ok=True, reason='monitoring_interruption')
    if kind == 'action':
        ok = (st.subtask.name == first and abs(entry.schedule_start_time - start) <= DISPATCH_TOL
              and abs(entry.schedule_start_time + (entry.schedule_nav_time or 0.0) - interaction) <= DISPATCH_TOL)
        return dict(info, ok=ok, reason='exact_action' if ok else 'action_mismatch')
    if st.subtask.subtask_type == 'WAIT':
        end_ref = start if kind == 'short_wait' else interaction
        ok = (abs(entry.schedule_start_time - now) <= DISPATCH_TOL and
              (abs(entry.schedule_end_time - end_ref) <= DISPATCH_TOL if kind == 'short_wait'
               else entry.schedule_end_time <= end_ref + DISPATCH_TOL))
        return dict(info, ok=ok, reason='wait_ok' if ok else 'wait_mismatch')
    return dict(info, ok=False, reason='unexpected_step')


def _finite(obj):
    """Strict-JSON sanitizer: non-finite floats become strings."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    return obj


def planning_windows(problem):
    """Per-process planning window actually encoded this call (for the diagnostics log)."""
    out = []
    for e in problem.edges:
        if e.kind != 'process':
            continue
        out.append(dict(source=e.source, target=e.target, mean=e.mean, variance=e.variance,
                        observed=e.observed, active=e.source in problem.completed_end,
                        planning_halfwindow=problem.tolerance if e.tolerance is None else e.tolerance,
                        relaxed=e.tolerance is not None))
    return out


def relaxed_edges_into(problem, target):
    """Unobserved (relaxed-window) process edges whose target is ``target``."""
    return [e for e in problem.edges if e.kind == 'process' and e.target == target
            and e.tolerance is not None]


GATE_MAX_ATTEMPTS = 3


def newly_completed(root_state, child_state):
    before = {e.subtask.name for e in root_state.completed_entries}
    return [e.subtask.name for e in child_state.completed_entries if e.subtask.name not in before]


class MonitoredRCPScheduler(Scheduler):
    """``rcp_initial_halfwindow`` enables the relaxed EXPERIMENT variant (default None: strict).

    Additional wrapper rule of that variant only (FIRST-MONITOR DISPATCH GATE): if the first
    task of the selected order is the target of a process edge that is still unobserved
    (relaxed window), RCP does not dispatch it.  While now < the SHARED monitoring trigger of
    that edge it dispatches the SHARED wait expansion of the UNMODIFIED shared candidate
    (logical start = shared due date), so the shared wait-monitor inserts the monitor with the
    shared trigger/timing/cost; the relaxed plan is discarded and RCP replans at the next
    boundary.  Once now >= trigger it dispatches per plan through the shared expansion but
    rejects any step that would complete the target unobserved (counted failure
    'monitor_gate_failure').  At most GATE_MAX_ATTEMPTS gate waits per target and every gate
    step must advance time, so there is no infinite loop.  Posteriors are never invented.
    """

    def __init__(self, *args, rcp_risk_budget=0.1, rcp_time_limit=120.0, rcp_max_tree_nodes=2000,
                 rcp_max_user_constraints=20000, rcp_diagnostics=None, rcp_initial_halfwindow=None,
                 **kwargs):
        if rcp_initial_halfwindow is not None and not (
                math.isfinite(rcp_initial_halfwindow)
                and rcp_initial_halfwindow >= constants.TIMING_TOLERANCE_ABS):
            raise ValueError('initial half-window must be finite and >= TIMING_TOLERANCE_ABS')
        super().__init__(*args, **kwargs)
        if not 0 <= rcp_risk_budget <= 1:
            raise ValueError('invalid risk budget')
        self.rcp_initial_halfwindow = rcp_initial_halfwindow
        self.gate_events = []
        self._gate_attempts = {}
        if not (rcp_time_limit > 0 and rcp_max_tree_nodes > 0):
            raise ValueError('limits must be explicit and positive')
        self.cost_calculator = ForbiddenHeuristic()
        self.rcp_risk_budget = rcp_risk_budget
        self.rcp_time_limit = rcp_time_limit
        self.rcp_max_tree_nodes = rcp_max_tree_nodes
        self.rcp_max_user_constraints = rcp_max_user_constraints
        self.rcp_diagnostics = rcp_diagnostics
        self.last_rcp_record = None
        self.planning_calls = 0

    def _score_expansion(self, current_node, candidate, all_candidates):
        return 0, 0.0

    def _record(self, **data):
        data.setdefault('call', self.planning_calls)
        self.last_rcp_record = data
        if self.rcp_diagnostics:
            p = Path(self.rcp_diagnostics)
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open('a') as f:
                f.write(json.dumps(_finite(json.loads(json.dumps(data, default=str))),
                                   allow_nan=False) + '\n')

    def _rollout_fn(self, root):
        subtasks = {s.name: s for s in root.state.remaining_subtasks}
        ah = self.action_handler

        def rollout(node, name):
            info = ah.get_actions_info(node, subtasks[name].execution.primitive_actions)
            if info is None or not info.success:
                return None
            nxt = node._replace(state=node.state._replace(
                current_time=node.state.current_time + info.cumulative_time,
                scene_positions=info.scene_positions, held_object=info.held_object))
            return Rollout(float(info.cumulative_time), float(info.first_nav_duration or 0.0), nxt)
        return rollout

    def _simulate_search(self, init_state):
        self._begin_search_session()
        t_call = time.perf_counter()
        self.planning_calls += 1
        now = float(init_state.current_time)
        try:
            root = SimulationNode(0.0, 0, next(self._counter), None, init_state, 0)
            ready, pending = self.constraint_handler.get_feasible_candidates(root)
            forced = self._get_forced_followup_monitoring_candidate(root, ready)
            if forced is not None:
                child = self._expand_single_subtask(root, forced, pending, ready)
                self._record(time=now, mode='forced_monitor', outcome='dispatched' if child else 'dispatch_failed',
                             dispatched=child.state.subtask.name if child else None,
                             wall_seconds=time.perf_counter() - t_call)
                return child
            base = dict(time=now, remaining=[s.name for s in init_state.remaining_subtasks])
            if self.rcp_initial_halfwindow is not None:
                last = init_state.completed_entries[-1] if init_state.completed_entries else None
                base.update(variant='relaxed_initial_window',
                            rcp_initial_halfwindow=self.rcp_initial_halfwindow,
                            last_step=None if last is None else dict(
                                name=last.subtask.name, type=last.subtask.subtask_type,
                                start=last.schedule_start_time, end=last.schedule_end_time))
            try:
                problem, skipped = build_problem(init_state, self.rcp_initial_halfwindow)
                base.update(edges=[e.__dict__ for e in problem.edges], skipped_edges=skipped,
                            completed=problem.completed_end)
                if self.rcp_initial_halfwindow is not None:
                    base.update(planning_windows=planning_windows(problem))
                t_conv = time.perf_counter()
                converted = convert(problem, self._rollout_fn(root), root,
                                    max_tree_nodes=self.rcp_max_tree_nodes,
                                    max_user_constraints=self.rcp_max_user_constraints)
                base.update(conversion=converted.stats,
                            conversion_wall_seconds=time.perf_counter() - t_conv)
                result = rcp_plan(converted, cc=self.rcp_risk_budget, now=now,
                                  time_limit=self.rcp_time_limit)
            except ResourceLimit as exc:
                self._record(**base, mode='rcp', outcome='resource_limit', message=str(exc),
                             conversion=exc.stats, wall_seconds=time.perf_counter() - t_call)
                return None
            except UnsupportedModel as exc:
                self._record(**base, mode='rcp', outcome='unsupported_model', message=str(exc),
                             wall_seconds=time.perf_counter() - t_call)
                return None
            except PlanningFailure as exc:
                self._record(**base, mode='rcp', outcome=exc.category, message=str(exc),
                             details=exc.details, wall_seconds=time.perf_counter() - t_call)
                return None
            candidates = {c.subtask.name: c for c in ready + pending}
            first = result.order[0]
            summary = dict(order=result.order, starts=result.starts, interactions=result.interactions,
                           ends=result.ends, schedule_risk_bound=result.schedule_risk_bound,
                           clark_exec_risk=result.clark_exec_risk, clark_value=result.clark_value,
                           planned_makespan=result.planned_makespan, process_risks=result.process_risks,
                           diagnostics=result.diagnostics)
            if first not in candidates:
                self._record(**base, mode='rcp', outcome='dispatch_mismatch', plan=summary,
                             message='selected first task is not a shared-machinery candidate',
                             wall_seconds=time.perf_counter() - t_call)
                return None
            interaction = result.interactions[first]
            start = result.starts[first]
            gated = (relaxed_edges_into(problem, first)
                     if self.rcp_initial_halfwindow is not None else [])
            gate = None
            if gated:
                gate = self._gate_info(root, first, gated, now, start, interaction)
                if gate['action'] == 'gate_wait':
                    return self._gate_wait(root, candidates[first], pending, ready, base, summary,
                                           gate, t_call)
                if gate['action'] == 'fail':
                    return self._gate_fail(base, summary, gate, t_call)
            candidate = replace(candidates[first], logical_interaction_start_time=interaction,
                                actual_interaction_start_time=interaction)
            kind = dispatch_kind(start, now, constants.EPSILON)
            if kind == 'action':
                child = self._expand_single_subtask(root, candidate, pending, ready)
            elif kind == 'short_wait':
                # The shared wait expansion ignores waits <= EPSILON; never start early:
                # an exact idle WAIT (no navigation) up to the PARIS start, then replan.
                sim = self._simulate_wait_subtask(root, candidate, idle_wait_duration=start - now,
                                                  nav_duration=0.0)
                child = None if sim is None else SimulationNode(
                    0.0, 1, next(self._counter), root, sim[2], 0)
            else:
                child = self._expand_single_wait(root, candidate, pending, ready)
            check = validate_dispatch(kind, child, now, start, interaction, first)
            outcome = 'dispatched' if child is not None and check['ok'] else (
                'dispatch_failed' if child is None else 'dispatch_mismatch')
            if gate is not None and child is not None:
                done = newly_completed(init_state, child.state)
                gate.update(child_completed=done)
                if first in done:   # would finish the target while its process is unobserved
                    gate.update(reason='target_would_complete_unobserved')
                    self._note_gate(gate, 'blocked')
                    self._record(**base, mode='rcp', outcome='monitor_gate_failure', plan=summary,
                                 dispatch_kind=kind, gate=gate,
                                 discarded_child=child.state.subtask.name,
                                 wall_seconds=time.perf_counter() - t_call)
                    return None
                gate.update(reason='post_trigger_shared_dispatch')
                self._note_gate(gate, 'passed_post_trigger')
            self._record(**base, mode='rcp', outcome=outcome, plan=summary, dispatch_kind=kind,
                         gate=gate,
                         dispatch_check=check,
                         dispatched=child.state.subtask.name if child else None,
                         dispatched_end=child.state.current_time if child else None,
                         wall_seconds=time.perf_counter() - t_call)
            return child if outcome == 'dispatched' else None
        finally:
            self._end_search_session()

    # ---- relaxed-variant first-monitor gate (shared machinery only) ----
    def _shared_triggers(self, root, target):
        out = []
        for variance, due in self._get_active_monitoring_intervals(root):
            if due.due_related_sub_name != target:
                continue
            ob = self._resolve_monitoring_obligation(root, variance_hint=float(variance), due=due)
            if ob is not None:
                out.append(dict(trigger=float(ob.trigger_time), due=float(ob.due.due_date),
                                variance=float(ob.variance)))
        return out

    def _gate_info(self, root, first, gated, now, start, interaction):
        attempts = self._gate_attempts.get(first, 0)
        info = dict(target=first, now=now, planned_start=start, planned_interaction=interaction,
                    edges=['%s->%s' % (e.source, e.target) for e in gated],
                    attempts_before=attempts)
        done = {e.subtask.name for e in root.state.completed_entries}
        if any(e.source not in done for e in gated):
            return dict(info, action='fail', reason='target_legal_before_source_completed')
        triggers = self._shared_triggers(root, first)
        info['shared_triggers'] = triggers
        if not triggers:
            return dict(info, action='fail', reason='no_shared_monitoring_obligation')
        t = min(x['trigger'] for x in triggers)
        info['trigger'] = t
        if now < t - constants.EPSILON:
            if attempts >= GATE_MAX_ATTEMPTS:
                return dict(info, action='fail', reason='gate_attempts_exhausted')
            return dict(info, action='gate_wait')
        return dict(info, action='dispatch_post_trigger')

    def _note_gate(self, gate, status):
        self.gate_events.append(dict(call=self.planning_calls, status=status,
                                     **{k: gate.get(k) for k in ('target', 'now', 'trigger', 'reason',
                                                                  'planned_interaction')}))

    def _gate_fail(self, base, summary, gate, t_call):
        self._note_gate(gate, 'failed')
        self._record(**base, mode='rcp', outcome='monitor_gate_failure', plan=summary, gate=gate,
                     wall_seconds=time.perf_counter() - t_call)
        return None

    def _gate_wait(self, root, shared_candidate, pending, ready, base, summary, gate, t_call):
        """Shared wait of the UNMODIFIED shared candidate; the relaxed plan is discarded."""
        target, now = gate['target'], gate['now']
        self._gate_attempts[target] = gate['attempts_before'] + 1
        gate.update(shared_candidate_logical_start=shared_candidate.logical_interaction_start_time)
        child = self._expand_single_wait(root, shared_candidate, pending, ready)
        ok, reason = False, 'no_child'
        if child is not None:
            st = child.state
            done = newly_completed(root.state, st)
            gate.update(child_subtask=st.subtask.name, child_type=st.subtask.subtask_type,
                        child_end=st.current_time, child_completed=done,
                        monitor_inserted=st.subtask.subtask_type == 'Monitor'
                        or any(n.startswith(MONITOR_PREFIX) for n in done))
            if target in done:
                reason = 'target_would_complete_unobserved'
            elif not st.current_time > now + DISPATCH_TOL:
                reason = 'gate_step_without_progress'
            else:
                ok, reason = True, 'gate_wait_shared'
        gate.update(reason=reason)
        self._note_gate(gate, 'gate_wait' if ok else 'failed')
        self._record(**base, mode='rcp', outcome='dispatched' if ok else 'monitor_gate_failure',
                     plan=summary, plan_status='discarded_by_gate', dispatch_kind='gate_wait',
                     gate=gate, dispatched=child.state.subtask.name if child else None,
                     dispatched_end=child.state.current_time if child else None,
                     wall_seconds=time.perf_counter() - t_call)
        return child if ok else None
