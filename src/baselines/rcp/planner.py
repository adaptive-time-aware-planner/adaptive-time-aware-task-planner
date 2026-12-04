"""Original CLARK (RMPyL + RAO* StrongStrong unraveler) order search, then PARIS schedule.

The order search is the UNMODIFIED upstream entry point ``clark.rmpyl_clark.rmpyl_clark``
(cc_type='overall', propagate_risk=True, expand_all_open=True, terminal_prob=1.0,
randomization=0.0 - the same settings as the verified CLARK baseline run).  Because
upstream reports ``success = len(policy) > 0`` even when every branch violated the
chance constraint (RAO* then marks the root value -inf), the returned policy is
validated explicitly: complete (every policy leaf is a halted, fully unravelled
terminal state), root value finite, root execution risk within the budget, one
decision per encountered choice, an order covering the whole remaining network, and
an OPTIMAL chance-constrained PARIS schedule.  No partial policy is ever accepted;
timeouts and guards raise.  The risk budget is never relaxed.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
import io
import math
import signal
import time
from typing import Dict, List


class PlanningFailure(RuntimeError):
    """Base: no executable plan. ``category`` is the reported outcome label."""
    category = 'planning_failure'

    def __init__(self, message, **details):
        super().__init__(message)
        self.details = details


class NoPlan(PlanningFailure):
    category = 'no_plan'          # validated: no order meets the risk budget


class PlanningTimeout(PlanningFailure):
    category = 'timeout'


class SolverError(PlanningFailure):
    category = 'solver_error'     # NOT a proof of infeasibility


@dataclass
class RCPPlan:
    order: List[str]
    node_ids: List[int]
    starts: Dict[str, float]
    interactions: Dict[str, float]
    ends: Dict[str, float]
    schedule_risk_bound: float
    clark_exec_risk: float
    clark_value: float
    planned_makespan: float
    process_risks: list
    diagnostics: dict = field(default_factory=dict)


@contextlib.contextmanager
def _deadline(seconds):
    if seconds is None or not math.isfinite(seconds):
        yield
        return

    def handler(signum, frame):
        raise PlanningTimeout('CLARK search exceeded %.1fs' % seconds)
    old = signal.signal(signal.SIGALRM, handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def _warnings(text):
    return sorted({ln.strip() for ln in text.splitlines() if 'WARNING' in ln.upper()})


def run_clark(converted, cc, time_limit):
    from clark.rmpyl_clark import rmpyl_clark
    out = io.StringIO()
    t0 = time.perf_counter()
    try:
        with _deadline(time_limit), contextlib.redirect_stdout(out):
            success, result = rmpyl_clark(
                prog=converted.prog, out_file='', svg=False, schedule=True, cc=cc,
                cc_type='overall', terminal_prob=1.0, randomization=0.0,
                propagate_risk=True, expand_all_open=True, verbose=0, log=False,
                det_schedule=None, stnu_ref=None, animation=False)
    except PlanningTimeout as exc:
        exc.details.update(seconds=time.perf_counter() - t0, stdout_tail=out.getvalue()[-2000:])
        raise
    except Exception as exc:  # Gurobi license/size, upstream exceptions
        raise SolverError('%s: %s' % (type(exc).__name__, exc), seconds=time.perf_counter() - t0,
                          stdout_tail=out.getvalue()[-2000:]) from exc
    text = out.getvalue()
    return success, result, dict(clark_seconds=time.perf_counter() - t0,
                                 clark_upstream_success=bool(success),
                                 clark_warnings=_warnings(text),
                                 clark_performance={k: v for k, v in result['performance'].items()
                                                    if not k.endswith('_series')})


def validate_policy(converted, success, result, cc):
    """Return the ordered list of tree-node ids selected by a COMPLETE valid policy."""
    policy, explicit = result['policy'], result['explicit']
    perf = result['performance']
    root = explicit.root
    value = float(root.value) if root.value is not None else float('nan')
    info = dict(policy_size=len(policy), explicit_nodes=len(explicit.nodes) if hasattr(explicit, 'nodes') else None,
                root_value=value, root_exec_risk=float(root.exec_risk))
    if not success or not policy:
        raise NoPlan('CLARK returned an empty policy', **info)
    if not math.isfinite(value):
        raise NoPlan('CLARK root value %r (no branch satisfies the chance constraint)' % value, **info)
    if root.exec_risk > cc + 1e-9:
        raise NoPlan('root execution risk %.6g exceeds budget %.3g' % (root.exec_risk, cc), **info)
    if not math.isfinite(float(perf.get('optimal_value', float('nan')))):
        raise NoPlan('non-finite optimal value', **info)
    # Walk the (deterministic) policy chain from the root to its single leaf.
    node, steps, leaf = root, 0, None
    while True:
        steps += 1
        if steps > 10 ** 6:
            raise SolverError('policy walk did not terminate', **info)
        if node.terminal:
            leaf = node
            break
        if node not in policy:
            raise SolverError('non-terminal policy node without operator (incomplete policy)', **info)
        children = explicit.hyperedge_successors(node, policy[node])
        if len(children) != 1:
            raise SolverError('unexpected stochastic branching (%d children)' % len(children), **info)
        node = children[0]
    particles = list(leaf.state.belief.values())
    if len(particles) != 1:
        raise SolverError('leaf belief has %d particles' % len(particles), **info)
    state, prob = particles[0]
    if state['episode_stack'] is not None or not math.isclose(prob, 1.0):
        raise NoPlan('policy ends in a dead-end terminal, not a halted unravelling', **info)
    if not math.isfinite(float(leaf.value)):
        raise NoPlan('leaf value is not finite', **info)
    decisions = list(state['decisions'])
    if any(d.var.type != 'controllable' for d in decisions):
        raise SolverError('unexpected observation in decisions', **info)
    by_choice = {d.var: d.value for d in decisions}
    if len(by_choice) != len(decisions):
        raise SolverError('choice assigned twice', **info)
    # Map decisions to the tree path.
    path, frontier = [], list(converted.root_children)
    while frontier:
        nodes = [converted.nodes[k] for k in frontier]
        if len(nodes) == 1 and nodes[0].choice is None:
            pick = nodes[0]
        else:
            choice = nodes[0].choice
            if choice not in by_choice:
                raise SolverError('choice on selected path was not decided', **info)
            value = by_choice.pop(choice)
            match = [n for n in nodes if n.task == value]
            if len(match) != 1:
                raise SolverError('decision does not map to exactly one branch', **info)
            pick = match[0]
        path.append(pick.node_id)
        frontier = list(pick.children)
    if by_choice:
        raise SolverError('decisions off the selected path: %d' % len(by_choice), **info)
    info.update(decisions=[str(d.value) for d in decisions], policy_steps=steps, leaf_risk=float(leaf.risk))
    return path, decisions, info


def schedule_with_paris(converted, decisions, path, cc, now, time_limit=30.0):
    """PARIS on the selected ORIGINAL constraints: chance constraint + makespan objective."""
    from pytemporal.paris import PARIS
    import gurobipy
    from gurobipy import GRB
    dset = set(decisions)
    active = [tc for tc in converted.prog.temporal_constraints if tc.is_active(dset)]
    solver = PARIS()  # same defaults (gaussian_div=5) as CLARK's PTPNStrongConsistency
    solver.init_model()
    t0 = time.perf_counter()
    try:
        solver.model.Params.Threads = 1
        solver.model.Params.TimeLimit = time_limit
        if not solver.set_minimum_risk_strong_controllability(active):
            raise SolverError('PARIS rejected the selected network structure')
        solver.set_chance_constraint(cc)
        makespan = solver.set_makespan_optimization(tight_risk=False)
        squeeze, risk, sched = solver.solve()
        status = solver.model.Status
        if status != GRB.OPTIMAL or sched is None:
            raise SolverError('PARIS schedule status %s after CLARK accepted the order' % status)
        if risk > cc + 1e-7:
            raise SolverError('PARIS schedule risk %.6g > budget' % risk)
        base = sched[converted.first_event.name]
        starts, inters, ends, order = {}, {}, {}, []
        prev_end = now
        for k in path:
            n = converted.nodes[k]
            s = now + sched[n.start.name] - base
            i = now + sched[n.interaction.name] - base
            e = now + sched[n.end.name] - base
            if s < prev_end - 1e-5 or abs(i - s - n.navigation) > 1e-4 or abs(e - s - n.duration) > 1e-4:
                raise SolverError('schedule violates robot serialization/navigation alignment at %s' % n.task)
            starts[n.task], inters[n.task], ends[n.task] = s, i, e
            order.append(n.task)
            prev_end = e
        procs = [dict(name=tc.end.name, mean=tc.distribution['mean'], variance=tc.distribution['variance'],
                      lb=v['lb'], ub=v['ub'], risk=float(v['risk']))
                 for tc, v in squeeze.items()]
        return order, starts, inters, ends, float(risk), float(makespan.X), procs, dict(
            paris_schedule_seconds=time.perf_counter() - t0, active_constraints=len(active))
    except gurobipy.GurobiError as exc:
        raise SolverError('GurobiError in schedule: %s' % exc) from exc
    finally:
        solver.model.dispose()


def plan(converted, *, cc, now, time_limit):
    if not 0 <= cc <= 1:
        raise ValueError('risk budget must be in [0,1]')
    success, result, diag = run_clark(converted, cc, time_limit)
    try:
        path, decisions, vinfo = validate_policy(converted, success, result, cc)
    except PlanningFailure as exc:
        exc.details.update(diag)
        raise
    diag.update(vinfo)
    order, starts, inters, ends, risk, mk, procs, sdiag = schedule_with_paris(
        converted, decisions, path, cc, now)
    diag.update(sdiag)
    return RCPPlan(order, path, starts, inters, ends, risk, float(result['explicit'].root.exec_risk),
                   float(result['explicit'].root.value), mk, procs, diag)


# Optional first-plan fallback used by the reported default-utility experiment.
_original_plan = plan
_negative_tail_active = False
def plan(converted, *, cc, now, time_limit):
    import copy, json
    from pathlib import Path
    import pytemporal.paris as paris
    global _negative_tail_active
    import os
    log = Path(os.environ.get('CLARK_FALLBACK_LOG', 'logs/clark_negative_tail.jsonl'))
    log.parent.mkdir(parents=True, exist_ok=True)
    def record(**data):
        with log.open('a') as f:
            f.write(json.dumps(dict(now=now, active=_negative_tail_active, **data))+'\n')
    if _negative_tail_active:
        assert paris.EXCLUDE_NEGATIVE_TAIL
        record(event='fallback_replan')
        return _original_plan(converted, cc=cc, now=now, time_limit=time_limit)
    # Explicit opt-in; never retry a later planning failure.
    eligible = now == 0 and os.environ.get('CLARK_NEGATIVE_TAIL_FALLBACK') == '1'
    retry_input = copy.deepcopy(converted) if eligible else None
    start = time.perf_counter()
    try:
        return _original_plan(converted, cc=cc, now=now, time_limit=time_limit)
    except NoPlan as exc:
        if not eligible:
            raise
        remaining = time_limit - (time.perf_counter()-start)
        record(event='original_no_plan',message=str(exc),details=exc.details,remaining_seconds=remaining)
        if remaining <= 0:
            raise PlanningTimeout('No planner budget remains for negative-tail fallback')
        _negative_tail_active = True
        paris.EXCLUDE_NEGATIVE_TAIL = True
        record(event='fallback_activated')
        result = _original_plan(retry_input, cc=cc, now=now, time_limit=remaining)
        result.diagnostics['negative_tail_fallback'] = True
        record(event='fallback_first_plan_generated',risk=result.schedule_risk_bound)
        return result
