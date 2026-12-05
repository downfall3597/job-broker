# Shared GPU Job Broker

A take-home exercise submission: a simulated service that accepts ML
jobs from teams, places them on simulated cloud nodes, starts/stops
those nodes to control cost, and reports cost per team. Everything runs
on a discrete-event simulated clock — no real sleeps, no real GPUs.

- **Design decisions and the reasoning behind each** (fairness, cost
  attribution, security/no-co-location, restart safety, interruptible
  nodes, provider-failure handling, what got cut): [`docs/DESIGN.md`](docs/DESIGN.md)
- **Trace replay results and analysis** (requirement 8 — data cleaning,
  wait-time percentiles, fairness-vs-FIFO policy comparison):
  [`docs/TRACE_REPLAY.md`](docs/TRACE_REPLAY.md)

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Requires Python 3.10+ (developed/tested on 3.14).

## Run the tests

```bash
source .venv/bin/activate
python -m pytest tests/ -q
```

40 tests, runs in well under a second. Covers: idempotent submission,
bin-packing/placement, the no-cross-team-co-location security rule, the
idle reaper, priority + fairness queue ordering, cost attribution
(including the 10-minute minimum and idle-time billing), restart
safety (a fresh `JobBroker` reloading the same SQLite file reconstructs
identical state and resumes the clock), provider-failure handling
(`CapacityUnavailable` cooldown/retry, never-ready nodes, interruptible
reclaim), and the HTTP API itself.

## Replay the trace (requirement 8)

```bash
source .venv/bin/activate
python -m sim.replay
```

Runs in ~1.3s. Prints what data-cleaning was applied to
`data/01a_trace.csv` (it's deliberately imperfect — see
[`docs/TRACE_REPLAY.md`](docs/TRACE_REPLAY.md) for what was found and
why each was handled the way it was), then wait-time percentiles and
cost per team under the default policy and one alternative.

## Run the live HTTP server

```bash
source .venv/bin/activate
python -m broker.main
```

Starts on `http://localhost:8000` (override with `BROKER_PORT`). State
persists to `./brokerdata.db` (override with `BROKER_DB`) — stop the
process and start it again and jobs/nodes/cost history are all still
there, clock resumed from where it stopped.

In live mode the clock tracks wall-clock time (a background heartbeat
ticks it once a second), so a node really does take a handful of real
minutes to become ready — use `POST /admin/advance_time` to skip ahead
for a demo instead of waiting.

### API reference

All request/response bodies are JSON.

**`POST /jobs`** — submit a job. Idempotent on `client_key`: submitting
the same key twice returns the original job, does not create a second
one.
```bash
curl -s localhost:8000/jobs -X POST -H 'Content-Type: application/json' -d '{
  "client_key": "my-unique-key-1",
  "team": "vision",
  "gpus": 1,
  "estimated_minutes": 30,
  "priority": "normal"
}'
```
Returns a `Job` (`id`, `state`, `node_id`, timestamps, ...). `gpus` must
be 1, 2, 4 or 8. `priority` is `low` | `normal` | `high`.

**`GET /jobs/{job_id}`** — fetch one job. 404 if unknown.

**`POST /jobs/{job_id}/cancel`** — cancel a queued or running job.
Cancelling an already-terminal job is a no-op that returns its current
state (not an error).

**`GET /jobs?team=&state=`** — list all jobs, optionally filtered.

**`GET /queue`** — list jobs currently queued and not yet placed on any
node.

**`GET /nodes`** — list every node (alive and historical), its type,
state, team lock, free GPU count, and the jobs on it.

**`GET /cost?start=<epoch_s>&end=<epoch_s>`** — GPU-hours and cost per
team for the window `[start, end)`, plus `total_cost`. A node that
billed time with no job ever on it shows up under the `_unattributed`
team (see DESIGN.md §6) rather than being folded into a real team's
number.

**`POST /admin/advance_time`** — `{"seconds": 600}` jumps the simulated
clock forward 600 seconds and processes everything that becomes due,
without waiting. Demo/testing convenience, not part of the "real"
interface a team's tooling would call.

**`GET /healthz`** — `{"ok": true, "sim_time": ...}`.

## Project layout

```
broker/
  models.py    data model: Job, Node, node-type catalogue, enums
  clock.py     discrete-event simulated clock (manual for tests/replay,
               wall-clock-tracking for the live server)
  provider.py  fake cloud provider: launch delays, never-ready nodes,
               bursty CapacityUnavailable, interruptible reclaim
  store.py     SQLite persistence (restart safety)
  engine.py    the broker itself: scheduling, fairness, idle reaper,
               cost attribution, restart rehydration
  api.py       FastAPI HTTP layer
  main.py      live entrypoint (python -m broker.main)
sim/
  replay.py    trace replay driver (requirement 8)
tests/         pytest suite (see "Run the tests" above)
docs/
  DESIGN.md       policy decisions and the reasoning behind each
  TRACE_REPLAY.md replay results, data-cleaning notes, policy comparison
data/           the exercise's provided data files, copied in so the
                repo is self-contained (runs with nothing outside it)
```

## What's built vs. cut

Per the exercise's own guidance on the 3-hour cap, this submission
prioritizes requirements 1-4 and 7 (submission/idempotency, scheduling,
idle reaper, job lifecycle, restart safety) being solid and tested, a
working (not minimal) version of 6 (cost report with idle attribution),
and the trace replay with a policy comparison for 8. Requirement 5
(fairness) is implemented and specifically evidenced in the trace
replay write-up, not left as an unmeasured claim. What's simplified or
cut, and why, is itemized in [`docs/DESIGN.md` §11](docs/DESIGN.md).

The Retrieval/AI track (failure-log search) is a separate submission
component — see its own README once added.

## AI tool usage

Built with Claude Code (Claude Sonnet 5.5, Anthropic) as a pair-programming
tool for the full implementation: architecture discussion, the design
document, all source code, the test suite, and this documentation.
Every design decision was reviewed and the reasoning is written out in
`docs/DESIGN.md` specifically so it can be explained and defended
without the tool present, per the exercise's "interviews are without
AI" rule.

## Time log

*[Fill in: start/finish timestamps and approximate hours actually
spent, including AI tool time, per the exercise's honesty requirement.
This file intentionally doesn't guess that number for you.]*
