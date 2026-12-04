# Monitored comparison policies

Run commands from the repository root with the project environment activated.
Use Python 3.10 for the legacy CLARK dependency stack. The common task parser loads
`sentence-transformers/all-MiniLM-L6-v2`; download/cache it before offline runs.
AI2-THOR needs a supported graphics/display backend. These policies do not require
an LLM API key when using `--observation-mode synthetic_gaussian`.

## EDF and CPM with monitoring

```bash
python scripts/run_monitored_baseline.py edf_monitor --simulation --cloud-rendering
python scripts/run_monitored_baseline.py cpm_monitor --simulation --cloud-rendering
```

Both accept the main planner's `--scene`, `--case`, `--instruction`, task-folder,
prior, ground-truth and observation arguments. Use a separate output directory
or ablation name per trial. Inspect all main-runner options with:

```bash
PYTHONPATH=.:src python src/dag_bayesian.py --help
```

EDF ranks precedence-feasible candidates by their temporal release/deadline target.
CPM preserves this repository's legacy path enumeration and longest-fitting filler
rule; it is not a generic textbook CPM implementation. Both commit only the next
action or wait/monitor prefix, then replan with the shared observation and belief
update machinery. Neither uses the adaptive planner's beam score for ranking.
The original unmonitored CPM/EDF entry points remain available.

## CLARK / RMPyL / RAO* / PARIS

Install the pinned upstream sources and the solver in the active environment:

```bash
python scripts/baselines/setup_clark.py
python -m pip install gurobipy==13.0.0
```

A valid Gurobi license with sufficient model capacity is required for larger tasks.
The installer preserves upstream licenses and fetches CLARK, RMPyL and PyTemporal
from their upstream repositories, plus the RAO* fork used by the experiments.
It applies Python compatibility fixes and the explicit negative-tail patch.
No author account, private checkout, Docker image or host path is required.

Strict planning (no initial-window relaxation or negative-tail fallback):

```bash
python scripts/run_monitored_baseline.py clark \
  --simulation --cloud-rendering --rcp-risk-budget 0.1 \
  --rcp-diagnostics logs/clark_strict.jsonl
```

Reported default-utility experiment configuration:

```bash
python scripts/run_monitored_baseline.py clark \
  --simulation --cloud-rendering \
  --init_prior_mean 100 --init_prior_variance 1600 \
  --rcp-risk-budget 0.1 --rcp-initial-halfwindow 120 \
  --rcp-time-limit 600 --negative-tail-fallback \
  --rcp-diagnostics logs/clark_default.jsonl \
  --fallback-log logs/clark_default_fallback.jsonl
```

Select the same task, scene, prior, seed and observation settings for paired trials.
The reported prior sweep uses 60, 80, 100, 120 and 140. Use one fresh process per
trial: fallback state persists for subsequent replans within that trial.

The adapter builds the remaining task network, calls original CLARK/RAO* for order
selection, validates the complete policy and risk, then calls PARIS to extract
dispatch times. Choice utilities are zero (original default utility), not an
incremental makespan reward. With `--rcp-initial-halfwindow 120`, an unobserved
process uses a ±120-second planning window and the monitoring gate prevents its
follow-up from completing unobserved; observed processes use the shared ±12.5-second
window. Evaluation tolerance remains ±12.5 seconds.

The opt-in fallback applies only when the first call at time zero raises `NoPlan`.
It excludes negative Gaussian tail mass from risk without renormalizing, uses the
remaining planning time budget, and records activation. It is an experimental
model adjustment, not a claim that upstream CLARK uses that convention. Later
planning failures, timeouts and solver errors are not silently retried as successes.
An empty execution can have no ordinary result JSON: inspect the diagnostics and
keep that attempted trial in failure accounting.

## Tests

With the above dependencies and sentence-model cache available:

```bash
PYTHONPATH=.:src:.external/clark:.external/clark/clark_repo \
  python -m unittest discover -s tests
```

Tests cover CPM dispatch rules, EDF temporal targets, CLARK conversion, policy
validation, solver dispatch and the relaxed-window monitoring gate. They are
renderer-free tests; they do not substitute for a full simulator benchmark.
