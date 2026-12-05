# Design decisions — Job Broker

This file records the assumptions and policy choices the exercise asks for,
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
   minutes) before the scheduler tries launching that type again — the
   spec says these failures come in bursts, so retrying immediately on
   every scheduler tick would just hammer the provider during an outage.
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
  a 10-minute high-priority job is rarely the right trade, and the
  exercise gives no basis for estimating remaining runtime at decision
  time, only `estimated_minutes` at submission). Documented as the
  simplifying assumption; preemption is flagged as a stretch extension in
  the README, not built.
- **Fairness across teams**: within a priority tier, jobs are ordered not
  by plain FIFO but by each team's **recent GPU-hour consumption**
  (least-consumed-first — a lightweight weighted fair-share / "shortest
  job... no, least-served-first" scheduler). This keeps priority as the
  primary signal (it's an explicit, intentional input from the submitter)
  while stopping one heavy team from starving others at the same priority
  level, which is the concrete failure mode Finance's "bill doubled" quote
  implies if one team floods the queue. Consumption is measured over a
  rolling window (default: last 24 simulated hours) so a team's history
  doesn't permanently penalize it once its load drops.

## 6. Cost attribution (incl. idle time)

Finance's complaint is literally "who is accountable for idle time" — so
idle cost is **not** hidden or evenly smeared across all teams regardless
of use. Per node:
- Busy GPU-seconds are attributed to the team(s) that ran jobs on that
  node, pro-rated by GPU-seconds actually used.
- Idle GPU-seconds on a node (powered on, zero running jobs) are
  attributed to whichever team(s) used that node at all during its
  lifetime, **pro-rated by their share of that node's busy time** — i.e.
  if a node is used entirely by `vision` and then sits idle before the
  reaper kills it, `vision` eats that idle cost; if two teams shared it,
  idle cost splits by their usage share.
- A node that never ran any job at all (e.g. it became `ready` but was
  immediately superseded, or billing during a launch that later turned out
  `CapacityUnavailable`/never-ready) has its cost booked to an explicit
  **`_unattributed` bucket**, reported separately in the cost report, never
  silently folded into a real team's number. This bucket is exactly the
  "who is accountable" number Finance asked for — it isolates cost caused
  by scheduler/provider overhead rather than any team's actual usage.
- GPU-hours in the report = `job.gpus_requested × hours_run`, per the
  clarification, independent of node sharing.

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
  only (a simplification of "5% of node-hours," not a literal bursty
  process like capacity failures — the spec allows modeling this "as you
  see fit").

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
  minutes (billing starts at launch per the spec), then the node is
  discarded and any job reserved on it is returned to the queue.
- `launch_node()` can also raise `CapacityUnavailable` synchronously
  (before any billing starts) — handled with the per-node-type cooldown
  described in §3.
- Capacity failures are modeled as **bursty**: an internal Bernoulli
  process per node type with a short "outage" state (geometically-
  distributed duration) that temporarily multiplies the failure
  probability, rather than i.i.d. failures each call — matches "such
  problems tend to come in bursts."

## 10. Restart safety

Every state transition (job submitted/placed/completed/cancelled, node
launched/ready/terminated/reclaimed, clock advanced) is written to SQLite
synchronously in the same call that causes it — there is no separate
in-memory-only state that could diverge from disk. On startup, the broker
loads the latest persisted state (jobs, nodes, cost ledger, last clock
value) and **resumes the clock from where it stopped**; nodes that were
alive at shutdown are still modeled as alive and billing, per the
clarification ("nodes in your fake provider are still alive and billing").
Pending timers (node-ready-at, node-timeout-at, idle-deadline) are
recomputed from stored absolute timestamps, not re-derived from "time
since restart," so a restart doesn't reset any clock.

## 11. What's cut / simplified (time-box honesty)

- No preemption (see §5).
- Fair-share uses a simple rolling-window consumption counter, not a
  full weighted DRF (dominant resource fairness) algorithm.
- Retry/backoff on capacity failure is a fixed cooldown, not exponential.
- No auth/multi-tenancy on the HTTP API itself (teams are a field in the
  request body, trusted as given) — a real system would authenticate the
  caller's team rather than take it as a parameter in the request body.
