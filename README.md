# Shared GPU Job Broker

A simulated service that accepts ML jobs from teams, places them on
simulated cloud nodes, starts/stops those nodes to control cost, and
reports cost per team. Everything runs on a discrete-event simulated
clock — no real sleeps, no real GPUs.

- **Design decisions and the reasoning behind each** (fairness, cost
  attribution, security/no-co-location, restart safety, interruptible
  nodes, provider-failure handling, known limitations): [`docs/DESIGN.md`](docs/DESIGN.md)
- **Trace replay results and analysis** (data cleaning, wait-time
  percentiles, fairness-vs-FIFO policy comparison):
  [`docs/TRACE_REPLAY.md`](docs/TRACE_REPLAY.md)
- **Flow diagrams** (system shape, job/node state machines, the
  placement decision tree, cost attribution, restart rehydration, plus
  a one-page cheat sheet): [`docs/FLOW.md`](docs/FLOW.md)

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

## Replay a trace

```bash
source .venv/bin/activate
python -m sim.replay
```

Runs in ~1.3s. Prints what data-cleaning was applied to `data/trace.csv`
(real submission logs are messy — see [`docs/TRACE_REPLAY.md`](docs/TRACE_REPLAY.md)
for what was found and why each issue was handled the way it was), then
wait-time percentiles and cost per team under the default policy and
one alternative.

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
without waiting. A demo/testing convenience, not part of the "real"
interface a team's own tooling would call.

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
  replay.py    trace replay driver
tests/         pytest suite (see "Run the tests" above)
docs/
  DESIGN.md       policy decisions and the reasoning behind each
  TRACE_REPLAY.md replay results, data-cleaning notes, policy comparison
data/           sample trace and log data used by the replay driver,
                included so the repo is self-contained
```

## Status

Submission/idempotency, scheduling, the idle reaper, job lifecycle, and
restart safety are solid and tested. Cost reporting (with idle-time
attribution) and fairness are implemented and the fairness policy is
backed by measured numbers in the trace replay write-up, not left as an
unmeasured claim. What's simplified or left for later, and why, is
itemized in [`docs/DESIGN.md` §11](docs/DESIGN.md).

A failure-log retrieval endpoint (semantic search over past job
failures, using the sample data under `data/`) is planned as a follow-up
component.
