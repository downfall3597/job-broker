# Flow diagrams — quick revisit reference

A visual companion to `DESIGN.md` and the code itself. Read top to bottom:
system shape → one request's path → the two state machines → the
placement decision tree → cost attribution → restart rehydration →
a one-page cheat sheet of everything worth having cold.

## 1. System shape — who calls what

```mermaid
flowchart LR
    Client["HTTP client\n(curl / UI / sim.replay)"] --> API["api.py\nFastAPI handlers"]
    API -->|"tick() first,\nthen the real call"| Engine["engine.py\nJobBroker"]
    Engine --> Clock["clock.py\nSimClock\n(event heap)"]
    Engine --> Provider["provider.py\nFakeCloudProvider"]
    Engine --> Store["store.py\nSQLite"]
    Heartbeat["background heartbeat\n(live mode only, 1s loop)"] --> Engine
```

Dependency injection all the way down: `JobBroker` never constructs its
own `Store`/`SimClock`/`FakeCloudProvider` — that's what lets the exact
same engine run under pytest (manual clock, deterministic provider),
`sim/replay.py` (manual clock, real trace data), and the live server
(wall-clock-tracking clock, random provider) with zero branching inside
the engine itself.

## 2. One HTTP request, start to finish

```mermaid
sequenceDiagram
    participant C as Client
    participant A as api.py handler
    participant E as JobBroker
    participant K as SimClock
    C->>A: POST /jobs {client_key, team, gpus, ...}
    A->>E: broker.tick()
    E->>K: clock.tick(now) — drain anything already due
    Note over E: node-ready / job-complete / idle-reap /\nreclaim callbacks may fire here first
    A->>E: broker.submit_job(...)
    E->>E: idempotency check (client_key)
    E->>E: _run_scheduling_pass() — try to place it now
    E-->>A: Job
    A-->>C: JobResponse (200) or 404/422
```

Every handler ticks *before* acting — that's the one line
(`broker.tick()`) that guarantees state is always caught up to "now,"
no matter when a request happens to arrive.

## 3. Job state machine

```mermaid
stateDiagram-v2
    [*] --> QUEUED: submit_job()\n(new client_key)
    QUEUED --> QUEUED: _try_place finds a LAUNCHING\nnode of same team → reserved,\nnode_id set, still QUEUED
    QUEUED --> RUNNING: node is/becomes READY →\n_attach_job_to_node or _on_node_ready
    RUNNING --> SUCCEEDED: _on_job_complete\n(forced_outcome=None, the normal case)
    RUNNING --> FAILED: _on_job_complete\n(replay only: forced_outcome=FAILED)
    QUEUED --> CANCELLED: cancel_job() while queued
    RUNNING --> CANCELLED: cancel_job() while running
    RUNNING --> QUEUED: node reclaimed (interruptible)\nor never became ready —\nrestart_count += 1
```

Key conditions on each arrow:
- **QUEUED → RUNNING** only happens once the node is `READY`. A job
  reserved on a `LAUNCHING` node stays `QUEUED` with `node_id` already
  set — it's "placed" before it's "running."
- **RUNNING → QUEUED** (the bounce-back) is the *only* way `restart_count`
  increments. It happens for exactly two reasons: a never-ready node
  timing out, or an interruptible reclaim notice elapsing. Both route
  through the same `_terminate_node(..., requeue=True)`.
- Idempotent resubmission (same `client_key` twice) never creates a
  second node in this diagram at all — `submit_job` returns the
  existing `Job` before any state transition logic runs.

## 4. Node state machine

```mermaid
stateDiagram-v2
    [*] --> LAUNCHING: _try_place launches a new node\n(provider.launch() succeeded)
    LAUNCHING --> READY: _on_node_ready\n(4-8 min delay elapsed)
    LAUNCHING --> FAILED_TO_START: _on_never_ready\n(~3% chance, 15 min timeout)
    READY --> TERMINATED: idle reaper\n(empty > idle_timeout_minutes)
    READY --> TERMINATED: interruptible reclaim\n(_on_reclaim, 2 min notice elapsed)
    LAUNCHING --> LAUNCHING: provider.launch() raised\nCapacityUnavailable — no node\ncreated at all, type cools down 2 min
```

Note the last arrow is a bit of a fiction for diagram purposes — a
`CapacityUnavailable` launch attempt never actually creates a `Node`
object; nothing transitions, the job just stays `QUEUED` and that node
*type* (not this node) enters `_cooldown_until` for 2 minutes. It's
included here because it's the fourth thing that can happen when
`_try_place` tries to get a job onto hardware, and it's easy to forget
in the heat of an interview that it produces *no* node at all.

## 5. Placement decision tree (`_try_place`)

```mermaid
flowchart TD
    Start["_try_place(job)"] --> C1{"READY node exists with\nfree_gpus >= job.gpus AND\ncurrent_team in (None, job.team) AND\nnot reclaim_pending?"}
    C1 -->|yes| Best1["best-fit pick:\nmin(free_gpus - job.gpus)"] --> Attach["_attach_job_to_node\n→ RUNNING immediately"]
    C1 -->|no| C2{"LAUNCHING node exists with\nfree_gpus >= job.gpus AND\ncurrent_team in (None, job.team)?"}
    C2 -->|yes| Best2["best-fit pick"] --> Reserve["_attach_job_to_node\n→ stays QUEUED, node_id set"]
    C2 -->|no| C3{"alive node count\n>= 10 (MAX_NODES_ALIVE)?"}
    C3 -->|yes| Stay1["stays QUEUED,\nnothing created"]
    C3 -->|no| C4{"this node type\nstill in cooldown?"}
    C4 -->|yes| Stay2["stays QUEUED,\nwait out the cooldown"]
    C4 -->|no| C5{"provider.launch(type)\nraises CapacityUnavailable?"}
    C5 -->|yes| Cooldown["start 2-min cooldown\nfor this node type"] --> Stay3["stays QUEUED"]
    C5 -->|no| New["new Node, LAUNCHING,\ninterruptible = (priority==low\nAND use_interruptible_for_low)"] --> Schedule["schedule _on_node_ready\nor _on_never_ready at due_at"] --> Reserve
```

The `None`-team branches in `C1` and `C2` are the fix from the live
walkthrough — before, `C2` required an exact team match, so an
abandoned `LAUNCHING` node (every job on it cancelled before it became
ready) could never be reclaimed by anyone and just wasted money until
it idle-timed-out.

## 6. Cost attribution — one node's timeline

```mermaid
flowchart LR
    L["launched_at\n(billing starts)"] --> S1["segment: team=vision\n(busy, from first job attached)"]
    S1 --> S2["segment: team=None\n(idle, job_ids emptied)"]
    S2 --> S3["segment: team=nlp\n(busy, different team reused it later)"]
    S3 --> T["terminated_at\n(idle reaper / reclaim / never-ready)"]
```

- Each segment is one row in the `segments` table; exactly one is ever
  open (`end IS NULL`) at a time.
- `billed_seconds = max(10-min minimum, terminated_at - launched_at)`.
- `scale = billed_seconds / sum(all segment durations)` — normally `1`;
  `>1` only when the node's real life was shorter than the 10-minute
  minimum, stretching every segment proportionally so they still sum to
  the true bill.
- Each busy segment's team pays for its own time, `×scale`, in full —
  **not** divided by GPU count, since the whole node is reserved for
  that team regardless of how many of its GPUs are in use.
- Idle segments split across whichever team(s) had a busy segment on
  this node *within the queried window*, proportional to their share of
  that window's busy time. A node with **no** busy segment in the
  window at all (e.g. billed 15 min for a never-ready node whose only
  reserved job had already been cancelled) bills 100% to
  `_unattributed`.

## 7. Restart rehydration (`_load`)

```mermaid
flowchart TD
    A["clock.restore(stored sim_time)"] --> B["load all Jobs from SQLite\ninto self.jobs"]
    B --> C["load all Nodes from SQLite;\njob_ids rebuilt by querying\njobs WHERE node_id=? AND\nstate IN (queued, running)"]
    C --> D{"node.state == LAUNCHING\nand due_at set?"}
    D -->|yes, never_ready| E1["re-schedule _on_never_ready\nat the stored due_at"]
    D -->|yes, else| E2["re-schedule _on_node_ready\nat the stored due_at"]
    D -->|node READY + reclaim_pending| E3["re-schedule _on_reclaim\nat the stored due_at"]
    C --> F{"any job RUNNING\nwith started_at set?"}
    F -->|due time <= now| G1["schedule _on_job_complete\nimmediately (now)"]
    F -->|due time > now| G2["schedule _on_job_complete\nat the real due time"]
    G1 & G2 & E1 & E2 & E3 --> H["_schedule_idle_sweep() +\n_schedule_reclaim_sweep()\n(restart the two recurring chains)"]
    H --> I["tick(until=now)\n— drain anything already due\nbefore any external caller\ncan observe stale state"]
```

The `job_ids` rebuild step in box **C** is exactly where the first bug
lived: it originally only matched `state='running'`, so a job reserved
(but not yet running) on a still-`LAUNCHING` node came back with an
*empty* `job_ids` on that node — invisible to `_on_node_ready`, and
invisible to `list_queue()` too (since its `node_id` was still set,
excluding it from "unplaced" jobs). Permanently stuck, both ends.

## 8. One-page cheat sheet

**Core trick:** everything is a discrete-event simulation on one
`SimClock` (a min-heap of `(time, seq, callback)`), not real sleeps.
`manual=True` for tests/replay (time only moves on `tick()`), wall-clock
tracking for the live server (a 1s-interval background heartbeat ticks
it, that's the one legitimate real `time.sleep` in the codebase).

**The three node types:** `gpu-s` (1 GPU, $1.00/hr), `gpu-m` (4, $4.50),
`gpu-l` (8, $8.50). A 2-GPU job always lands on `gpu-m` (no 2-GPU type
exists) — that wasted headroom is what best-fit placement tries to
backfill with other jobs later.

**Security:** a node is only ever occupied by one team at a time —
enforced as a hard placement constraint (`current_team` check), not a
preference. This is also *why* cost attribution is a clean timeline
partition instead of needing GPU-proportional splitting.

**Fairness:** priority first (absolute, no override), then each team's
trailing-24h GPU-hour consumption (least-consumed goes first), then
submission time. `use_fairness=False` collapses it to plain FIFO — used
for the A/B trace comparison.

**Idempotency:** unique `client_key` in SQLite; second submission with
the same key returns the *original* job untouched (first write wins),
checked against the store (not memory) since there's no in-memory index
by key.

**Provider failure modes:** ~3% of launches never become ready (15-min
timeout, billed for those 15 min, job requeued); `CapacityUnavailable`
can fire synchronously (bursty — an internal "outage" counter makes
several in a row fail together, not independent 2-3% rolls); interruptible
nodes (35% price, opt-in for `low` priority only) can be reclaimed with
a 2-minute notice (~5%/node-hour, checked every 5 sim-minutes). All three
failure modes requeue affected jobs and bump `restart_count` — nothing
is ever silently lost.

**Idle reaper:** only ever reaps `READY` nodes with zero jobs, idle for
> `idle_timeout_minutes` (default 10). A `LAUNCHING` node is *never*
reaped, by construction (the condition requires `state == READY`).

**Cost report:** two independent passes — GPU-hours straight from jobs
(`gpus × hours run`, regardless of node sharing), and dollar cost from
node-lifetime segments (busy-by-team / idle-prorated-by-busy-share /
`_unattributed` if never used). They're reported side by side and
*not* required to be proportional.

**Restart safety:** every mutation writes through to SQLite in the same
call that causes it. On load: restore the clock, rebuild jobs/nodes,
re-schedule every pending timer from its *stored absolute timestamp*
(not "time since restart"), restart the two recurring sweep chains,
then immediately drain anything already overdue before returning
control to the caller.

**Two real bugs found and fixed while walking the code (worth being
able to narrate from memory):**
1. *Restart bug* — `store._job_ids_on_node` only matched `state='running'`,
   so a job reserved-but-not-yet-running on a `LAUNCHING` node vanished
   from that node's `job_ids` after a restart — stuck `QUEUED` forever,
   invisible to `list_queue()` too. Fix: match `state IN ('queued', 'running')`.
2. *Cancel-path bug, two parts* — (a) `cancel_job`'s "should I re-run the
   scheduler" check read `job.node_id` *after* `_detach_job_from_node`
   had already cleared it to `None`, so cancelling a reserved-but-not-
   running job never triggered an immediate re-placement (fixed by
   capturing `had_node` before the detach call); (b) `_try_place`'s
   launching-node candidates required an exact team match with no
   `None` branch, so an *abandoned* launching node (every job on it
   cancelled) could never be reclaimed by anyone, unlike an idle
   `READY` node, which already allowed `None` (fixed to match).

**Trace replay headline result:** `vision` is 53% of all traffic and
dominates wait times under any policy. Switching the fairness tie-break
off (plain FIFO) cuts total cost ~7.7% but blows up `platform`'s
(5% of traffic) p99 wait from ~3 hours to ~30 hours — the concrete,
measured version of the cost-vs-fairness tension the exercise's
stakeholder quotes gesture at.
