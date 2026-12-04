"""tDAG -> RMPyL converter for RCP (Risk-bounded CLARK-PARIS).

Builds an EAGER recursive controllable-choice tree that contains every
precedence-legal order of the remaining robot subtasks.  Each tree node is one
robot action episode whose (deterministic) duration and first-navigation time
come from the shared ActionHandler rollout of that exact prefix, so travel and
held-object effects are prefix dependent.  All decisions have utility 0
(original RMPyL utility semantics; all required actions are equally valued; no
makespan reward and no heuristic ranking enters the order search).

Exogenous processes are NOT robot episodes.  For every process anchor instance
(the end event of the source action in a given branch, or a fixed past event
when the source already completed) a fresh latent event is attached by an
``uncontrollable_probabilistic`` Gaussian constraint, and every descendant
instance of the target is linked by a controllable window
``latent -> target interaction`` in ``[-tol, +tol]``.  These are added as RMPyL
user-defined temporal constraints so that CLARK's own guard mechanism
(support(start) AND support(end)) activates them only under the decisions of the
branch that contains them.  Interaction / latent events are not part of the
episode structure, so their supports are set explicitly to the support of the
event they are rigidly attached to (action start / anchor) after the tree is
complete.

This module has no simulator, Gurobi or ground-truth dependency; ``rollout`` is
an injected callback.  It never truncates the candidate set: exceeding a
resource guard raises :class:`ResourceLimit`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple


class ResourceLimit(RuntimeError):
    """Conversion exceeded an explicit size guard; no truncated model is returned."""

    def __init__(self, message, stats):
        super().__init__(message)
        self.stats = stats


class UnsupportedModel(ValueError):
    """The current tDAG/posterior cannot be represented faithfully."""


@dataclass(frozen=True)
class TemporalEdge:
    source: str
    target: str
    kind: str  # 'process' | 'consecutive' | 'deterministic_window' | 'min_separation'
    mean: float = 0.0
    variance: float = 0.0
    # Relaxed-variant only: per-edge planning half-window for a 'process' edge
    # (None = problem.tolerance, i.e. the original TIMING_TOLERANCE_ABS).
    tolerance: Optional[float] = None
    observed: Optional[bool] = None   # logging: original edge had a successful posterior update


@dataclass(frozen=True)
class Rollout:
    duration: float
    navigation: float
    next_state: object


@dataclass
class ConversionProblem:
    now: float
    remaining: Tuple[str, ...]
    predecessors: Dict[str, FrozenSet[str]]
    completed_end: Dict[str, float]
    edges: List[TemporalEdge]
    tolerance: float = 12.5
    consecutive_tolerance: float = 2.0


@dataclass
class TreeNode:
    node_id: int
    task: str
    parent: Optional[int]
    depth: int
    duration: float
    navigation: float
    start: object = None        # rmpyl Event
    interaction: object = None  # rmpyl Event
    end: object = None          # rmpyl Event
    choice: object = None       # rmpyl Choice that selects this node (None if forced)
    children: List[int] = field(default_factory=list)


@dataclass
class ConvertedProgram:
    prog: object
    nodes: Dict[int, TreeNode]
    root_children: List[int]
    first_event: object
    past_events: Dict[str, object]
    stats: dict


def classify_edge_semantics(problem: ConversionProblem):
    """Validate the edge list against the problem (raises UnsupportedModel)."""
    remaining = set(problem.remaining)
    for e in problem.edges:
        if e.target not in remaining:
            raise UnsupportedModel('edge target not remaining: %s' % (e,))
        if e.source not in remaining and e.source not in problem.completed_end:
            raise UnsupportedModel('edge source neither remaining nor completed: %s' % (e,))
        if not (math.isfinite(e.mean) and math.isfinite(e.variance)):
            raise UnsupportedModel('non-finite edge: %s' % (e,))
        if e.kind == 'process':
            if e.variance <= 0:
                raise UnsupportedModel('process edge with non-positive variance: %s' % (e,))
            if e.mean <= 0:
                raise UnsupportedModel('Gaussian process with non-positive mean: %s' % (e,))
            if e.tolerance is not None and not (math.isfinite(e.tolerance) and e.tolerance > 0):
                raise UnsupportedModel('invalid per-edge tolerance: %s' % (e,))
        elif e.tolerance is not None:
            raise UnsupportedModel('per-edge tolerance only allowed on process edges: %s' % (e,))
        elif e.kind in ('consecutive', 'deterministic_window', 'min_separation'):
            pass
        else:
            raise UnsupportedModel('unknown edge kind: %s' % (e,))


def convert(problem: ConversionProblem, rollout: Callable[[object, str], Optional[Rollout]],
            root_state: object, *, max_tree_nodes: int = 2000,
            max_user_constraints: int = 20000) -> ConvertedProgram:
    """Build the RMPyL program for the ENTIRE remaining network."""
    from rmpyl.rmpyl import RMPyL, Episode
    from rmpyl.defs import Event
    from rmpyl.constraints import TemporalConstraint

    t0 = time.perf_counter()
    classify_edge_semantics(problem)
    remaining = tuple(problem.remaining)
    if not remaining:
        raise UnsupportedModel('nothing to plan')
    done0 = frozenset(problem.completed_end)
    for n in remaining:
        missing = set(problem.predecessors.get(n, ())) - done0 - set(remaining)
        if missing:
            raise UnsupportedModel('predecessor %s of %s is neither completed nor remaining' % (missing, n))

    prog = RMPyL(name='rcp')
    nodes: Dict[int, TreeNode] = {}
    stats = dict(tree_nodes=0, leaves=0, dead_ends=0, rollout_calls=0,
                 rollout_infeasible_branches=0, choices=0, max_branching=0)
    counter = [0]

    def guard(extra_user=0):
        if stats['tree_nodes'] > max_tree_nodes:
            raise ResourceLimit('tree node guard %d exceeded' % max_tree_nodes, dict(stats))

    def build(state, done: FrozenSet[str], parent: Optional[int], depth: int):
        """Return (episode or None for empty, list of child node ids)."""
        todo = [n for n in remaining if n not in done]
        if not todo:
            stats['leaves'] += 1
            return None, []
        legal = [n for n in todo if set(problem.predecessors.get(n, ())) <= done]
        if not legal:
            raise UnsupportedModel('cyclic/unsatisfiable precedence among %s' % todo)
        branches, ids = [], []
        for name in legal:
            stats['rollout_calls'] += 1
            r = rollout(state, name)
            if r is None:
                stats['rollout_infeasible_branches'] += 1
                continue
            if not (math.isfinite(r.duration) and 0 <= r.navigation <= r.duration + 1e-9):
                raise UnsupportedModel('invalid rollout for %s: %r' % (name, r))
            counter[0] += 1
            k = counter[0]
            stats['tree_nodes'] += 1
            guard()
            start = Event(name='n%d:start:%s' % (k, name))
            end = Event(name='n%d:end:%s' % (k, name))
            act = Episode(start=start, end=end, action='n%d:%s' % (k, name),
                          duration={'ctype': 'controllable', 'lb': float(r.duration),
                                    'ub': float(r.duration)})
            node = TreeNode(k, name, parent, depth, float(r.duration), float(r.navigation),
                            start=start, end=end,
                            interaction=Event(name='n%d:interaction:%s' % (k, name)))
            nodes[k] = node
            rest, child_ids = build(r.next_state, done | {name}, k, depth + 1)
            node.children = child_ids
            branches.append((name, act if rest is None else prog.sequence(act, rest)))
            ids.append(k)
        if not branches:
            # Every legal action is geometrically infeasible here: an explicitly
            # inconsistent episode (risk 1 under PARIS), never a silent pruning.
            stats['dead_ends'] += 1
            dead = Episode(action='dead_end', duration={'ctype': 'controllable', 'lb': 0.0, 'ub': 0.0})
            prog.add_temporal_constraint(TemporalConstraint(start=dead.start, end=dead.end,
                                                            ctype='controllable', lb=1.0, ub=1.0))
            return dead, []
        stats['max_branching'] = max(stats['max_branching'], len(branches))
        if len(branches) == 1:
            return branches[0][1], ids
        stats['choices'] += 1
        ep = prog.decide({'name': 'choice_d%d_after_%s' % (depth, parent if parent else 'root'),
                          'domain': [b[0] for b in branches],
                          'utility': [0.0] * len(branches)},
                         *[b[1] for b in branches])
        for k in ids:
            nodes[k].choice = ep.start
        return ep, ids

    plan, root_children = build(root_state, done0, None, 0)
    if plan is None:
        raise UnsupportedModel('empty plan')
    # Root wrapper so that "now" is an explicit event preceding every robot action.
    now_ep = Episode(start=Event(name='now'), end=Event(name='now_end'), action='now',
                     duration={'ctype': 'controllable', 'lb': 0.0, 'ub': 0.0})
    prog.plan = prog.sequence(now_ep, plan)
    first = now_ep.start

    # Supports are final now; rigidly attached free events inherit them.
    for node in nodes.values():
        node.interaction.support = node.start.copy_support()

    user = []

    def add(tc):
        user.append(tc)
        if len(user) > max_user_constraints:
            raise ResourceLimit('user constraint guard %d exceeded' % max_user_constraints,
                                dict(stats, user_constraints=len(user)))
        prog.add_temporal_constraint(tc)

    for node in nodes.values():
        add(TemporalConstraint(start=node.start, end=node.interaction, ctype='controllable',
                               lb=node.navigation, ub=node.navigation))

    past = {}

    def past_event(name):
        if name not in past:
            ev = Event(name='past:%s' % name)
            elapsed = float(problem.now - problem.completed_end[name])
            if elapsed < -1e-6:
                raise UnsupportedModel('completed action %s ends in the future' % name)
            add(TemporalConstraint(start=ev, end=first, ctype='controllable',
                                   lb=max(0.0, elapsed), ub=max(0.0, elapsed)))
            past[name] = ev
        return past[name]

    by_task: Dict[str, List[TreeNode]] = {}
    for node in nodes.values():
        by_task.setdefault(node.task, []).append(node)

    def descendants(node_id):
        out, stack = [], list(nodes[node_id].children)
        while stack:
            k = stack.pop()
            out.append(nodes[k])
            stack.extend(nodes[k].children)
        return out

    counts = dict(process=0, window=0, consecutive=0, deterministic=0, min_separation=0)
    window_bounds = {}   # 'source->target' -> encoded RMPyL window bounds (aggregated over anchors)
    latent_counter = [0]
    for e in problem.edges:
        if e.source in problem.completed_end:
            anchors = [(past_event(e.source), by_task.get(e.target, []))]
        else:
            anchors = []
            for s_node in by_task.get(e.source, []):
                anchors.append((s_node.end, [d for d in descendants(s_node.node_id) if d.task == e.target]))
        for anchor, targets in anchors:
            if e.kind == 'process':
                latent_counter[0] += 1
                latent = Event(name='latent%d:%s->%s' % (latent_counter[0], e.source, e.target))
                latent.support = anchor.copy_support()
                add(TemporalConstraint(start=anchor, end=latent, ctype='uncontrollable_probabilistic',
                                       distribution={'type': 'gaussian', 'mean': float(e.mean),
                                                     'variance': float(e.variance)}))
                counts['process'] += 1
                tol = problem.tolerance if e.tolerance is None else float(e.tolerance)
                for t in targets:
                    add(TemporalConstraint(start=latent, end=t.interaction, ctype='controllable',
                                           lb=-tol, ub=tol))
                    counts['window'] += 1
                wb = window_bounds.setdefault('%s->%s' % (e.source, e.target),
                                              dict(lb=-tol, ub=tol, anchors=0, windows=0))
                assert wb['lb'] == -tol and wb['ub'] == tol
                wb['anchors'] += 1
                wb['windows'] += len(targets)
            elif e.kind == 'consecutive':
                for t in targets:
                    add(TemporalConstraint(start=anchor, end=t.start, ctype='controllable',
                                           lb=0.0, ub=problem.consecutive_tolerance))
                    counts['consecutive'] += 1
            elif e.kind == 'deterministic_window':
                for t in targets:
                    add(TemporalConstraint(start=anchor, end=t.interaction, ctype='controllable',
                                           lb=e.mean - problem.tolerance, ub=e.mean + problem.tolerance))
                    counts['deterministic'] += 1
            elif e.kind == 'min_separation':
                for t in targets:
                    add(TemporalConstraint(start=anchor, end=t.interaction, ctype='controllable',
                                           lb=e.mean, ub=float('inf')))
                    counts['min_separation'] += 1

    stats.update({'user_constraints': len(user), 'past_events': len(past),
                  'constraint_counts': counts,
                  'process_window_bounds': window_bounds,
                  'conversion_seconds': time.perf_counter() - t0})
    return ConvertedProgram(prog, nodes, root_children, first, past, stats)
