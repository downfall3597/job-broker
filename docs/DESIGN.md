# Design decisions — Job Broker

This file records the assumptions and policy choices behind the scheduler,
and the reasoning behind each. Written before most of the code, updated as
decisions change.

## 1. Simulated clock, not real sleeps

The broker is a **discrete-event simulation** driven by a single `SimClock`.
Instead of threads sleeping for minutes, every delayed effect (a node
becoming ready, a node failing to ever come up, an idle-reaper check, a job
finishing) is scheduled as an event at a future simulated timestamp. A
single `tick(until=...)` function pops and executes all events due by
`until`, advancing the clock as it goes.

Why this shape, specifically:
- It makes the exact same engine serve two very different callers:
  - the **HTTP API**, where each request first ticks the clock to "now"
    (wall-clock by default, or a value the caller passes — see below) and
    then performs the request;
  - **trace replay**, which just calls `tick(until=row.timestamp)` 495
    times in a loop with no sleeping at all — a week of trace replays in
    milliseconds.
- It makes the system deterministic and unit-testable: tests advance the
  clock by hand and assert on exact state, no flakiness from real timing.
- For an interactive demo, the API also exposes `POST /admin/advance_time`
  to jump the simulated clock forward without waiting — useful since nodes
  take "4-8 simulated minutes" to boot and a human isn't going to wait that
  long in a terminal.

## 2. Idempotent submission

`POST /jobs` takes a required `client_key`. The store has a unique index on
`client_key`; on conflict, the existing job is returned instead of creating
a new one (no error — replays and client retries are expected to resend the
same key). This is a dedup table keyed on `client_key -> job_id`, separate
from the jobs table, so a key reused with *different* payload still returns
the original job (first write wins) rather than silently updating it —
surprising silent mutation seemed worse than "idempotency key wins."

## 3. Placement / bin-packing policy

When a job is dequeued for placement:
1. Look at all `ready` nodes (not `launching`, not `draining`) with free
   GPUs `>= job.gpus`. Among candidates, pick the one with the **least**
   free GPU headroom after placement (best-fit, not first-fit) — this
   packs jobs tightly and leaves larger contiguous blocks free on other
   nodes for jobs that need them, reducing the chance we need to launch an
   extra node for a large request later.
2. If no existing node fits, launch a new node of the **smallest type that
   fits the request**: 1 GPU → `gpu-s`, 2 or 4 GPUs → `gpu-m`, 8 GPUs →
   `gpu-l`. (There's no 2-GPU node type, so a 2-GPU job always wastes 2
   GPUs of headroom on a `gpu-m` until something else backfills it — that
   headroom is exactly what best-fit placement above tries to recover.)
3. If `launch_node` raises `CapacityUnavailable`, the job stays queued and
   that node **type** enters a short cooldown (default 2 simulated
   minutes) before the scheduler tries launching that type again — capacity
   shortages tend to come in bursts, so retrying immediately on every
   scheduler tick would just hammer the provider during an outage.
   Other node types are not put in cooldown, so if e.g. `gpu-l` capacity is
   out, `gpu-s`/`gpu-m` jobs are unaffected.
4. While a chosen node is still `launching`, the job that triggered the
   launch is tentatively reserved on it (not re-offered to other placement
   attempts), but it still shows as `queued` externally until the node is
   `ready` and it actually starts running.

## 4. Security: no co-location across teams

Security's ask ("one team's data must never sit on a machine at the same
time as another team's job") is treated as a **hard constraint on
placement**, not a soft preference: step 1 above only considers nodes that
are either empty or already running jobs from the *same team*. This costs
GPU-hours (less bin-packing across teams) but it's the one requirement
above that's a correctness/compliance issue rather than an optimization
preference, so it wins over "My job should start within 10 minutes" and
over cost when they conflict. Documented trade-off: a lightly-loaded
multi-team workload will launch more nodes (and spend more on the 10-minute
minimum billing per node) than cross-team bin-packing would. This is
revisited in the trace-replay write-up with real numbers.

## 5. Priority and fairness

- **Priority** (`low`/`normal`/`high`) determines queue order, but does
  **not preempt running jobs**. High-priority jobs jump ahead of queued
  low/normal jobs of other teams; they do not kill or pause anything
  already running. Rationale: preemption throws away partially-completed
  work (jobs run minutes to days — killing an 18-hour job at hour 17 to run
  a 10-minute high-priority job is rarely the right trade, and there's no
  reliable way to estimate remaining runtime at decision time, only
  `estimated_minutes` at submission). Documented as the
  simplifying assumption; preemption is flagged as a stretch extension in
  the README, not built.
- **Fairness across teams**: within a priority tier, jobs are ordered not
  by plain FIFO but by each team's **recent GPU-hour consumption**
  (least-consumed-first — a lightweight weighted fair-share / "shortest
  job... no, least-served-first" scheduler). This keeps priority as the
  primary signal (it's an explicit, intentional input from the submitter)
  while stopping one heavy team from starving others at the same priority
  level, which is the concrete failure mode behind a doubled bill with a
  third of it idle, if one team floods the queue. Consumption is measured over a
  rolling window (default: last 24 simulated hours) so a team's history
  doesn't permanently penalize it once its load drops.

## 6. Cost attribution (incl. idle time)

Idle time is a real cost and someone needs to be accountable for it, so
idle cost is **not** hidden or evenly smeared across all teams regardless
of use. Node cost is billed per *node* (whole machine), not per GPU, so
the key observation — made easy by the §4 no-co-location rule — is that a
node is occupied by exactly one team at any instant it's occupied at all.
That makes attribution a straight timeline partition, no proportioning
needed within a busy stretch:

- A node's lifetime (`launch → terminate`) is split into contiguous
  segments: **busy-by-team-T** (≥1 of T's jobs running) or **idle**
  (zero jobs running, node still up and billing).
- Each busy segment's wall-clock cost (segment seconds × node's
  price-per-second) is billed **entirely to that segment's team** — not
  divided by GPU count, since the whole node is reserved for that team
  regardless of how many of its GPUs are actually in use.
- Idle segments are attributed to the team(s) who ever had a busy segment
  on that node, **pro-rated by each team's share of that node's total busy
  seconds**. Example: `vision` runs on a node for 40 minutes, the node
  then sits idle for 10 minutes before the reaper kills it — `vision`
  eats that idle cost (100% share, only user). If `vision` used it for 30
  min and `nlp` for 10 min (at different times, never concurrently) before
  10 idle minutes, idle cost splits 75/25.
- A node that **never ran any job at all** (e.g. billed for 15 minutes
  before `CapacityUnavailable`/never-ready, or reaped before anything was
  placed on it) has 100% of its cost booked to an explicit
  **`_unattributed` bucket**, reported separately in the cost report,
  never silently folded into a real team's number. This bucket is exactly
  the number that answers "who is accountable for this idle time" — it
  isolates cost caused by scheduler/provider overhead from any team's
  actual usage.
- **GPU-hours** in the report is a separate, simpler metric computed
  straight from each job, independent of node sharing or the cost split
  above: `job.gpus_requested × hours_the_job_actually_ran`. A team's
  dollar cost and its GPU-hours are reported side by side but are not
  required to be proportional to each other — that gap (e.g. a team
  with modest GPU-hours but high cost because it tends to submit small
  jobs that each still trigger a node launch) is itself a useful signal
  for whoever owns the cloud bill.

## 7. Interruptible nodes

Used **only for `low`-priority jobs**, opt-in per node launch (configurable
flag; default on for low priority). Rationale: 35% price is a large saving
and low-priority work is, by definition, the work whose owner said it's
OK to wait — it's also reasonable to let it be the work that can be
rudely interrupted. On a reclaim notice (modeled as 2 minutes before the
node disappears):
- Any `running` job on that node is set back to `queued` (not failed/
  cancelled) and re-enters the scheduler at the **front** of its priority
  tier (it already waited once) with `estimated_minutes` reduced by
  elapsed runtime isn't tracked — we don't know true remaining work from a
  single estimate, so it simply re-runs from scratch. This is a modeled
  simplification, documented as such.
- The lost node-hours are billed as normal (provider still charges up to
  the reclaim moment); the *interrupted* GPU-seconds already spent on the
  now-restarted job are **not** double-billed — cost is per node-second
  actually elapsed, not per job-attempt.
- Reclaim probability is modeled as an independent ~5%-per-node-hour
  Bernoulli check per idle-reaper-tick-interval on interruptible nodes
  only -- a simplification of "5% of node-hours" overall, not a literal
  bursty process like capacity failures.

## 8. Idle reaper

Configurable `idle_timeout_minutes` (default 10). A background check (run
on every clock tick, not a separate real-time thread) terminates any node
with zero `running`/reserved jobs for longer than the timeout. Nodes still
in `launching` are never reaped even if no job is "running" yet — they're
about to be used.

## 9. Node lifecycle & provider failure handling

- `launching → ready`: delay drawn uniformly from 4–8 simulated minutes.
- `launching → failed_to_start`: ~3% of launches, detected at exactly 15
  simulated minutes (provider's reported timeout). Billed for those 15
  minutes (billing starts at launch), then the node is discarded and any
  job reserved on it is returned to the queue.
- `launch_node()` can also raise `CapacityUnavailable` synchronously
  (before any billing starts) — handled with the per-node-type cooldown
  described in §3.
- Capacity failures are modeled as **bursty**: an internal Bernoulli
  process per node type with a short "outage" state (geometrically-
  distributed duration) that temporarily multiplies the failure
  probability, rather than i.i.d. failures each call — matches how
  capacity shortages tend to behave in practice: clustered, not
  independent.

## 10. Restart safety

Every state transition (job submitted/placed/completed/cancelled, node
launched/ready/terminated/reclaimed, clock advanced) is written to SQLite
synchronously in the same call that causes it — there is no separate
in-memory-only state that could diverge from disk. On startup, the broker
loads the latest persisted state (jobs, nodes, cost ledger, last clock
value) and **resumes the clock from where it stopped**; nodes that were
alive at shutdown are still modeled as alive and billing, since a real
fake-provider node keeps running (and billing) whether or not the broker
process is up. Pending timers (node-ready-at, node-timeout-at, idle-deadline) are
recomputed from stored absolute timestamps, not re-derived from "time
since restart," so a restart doesn't reset any clock. On load, the
broker immediately drains any event that's already due at the restored
clock time (e.g. a job that should have finished while the process was
down) rather than waiting for the next external call to notice.

## 11. Known limitations / future work

- No preemption (see §5).
- Fair-share uses a simple rolling-window consumption counter, not a
  full weighted DRF (dominant resource fairness) algorithm.
- Retry/backoff on capacity failure is a fixed cooldown, not exponential.
- No auth/multi-tenancy on the HTTP API itself (teams are a field in the
  request body, trusted as given) — a real system would authenticate the
  caller's team rather than take it as a parameter in the request body.
