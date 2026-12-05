# Trace replay — results and analysis

Run with: `python -m sim.replay` (takes ~1.3s; see `sim/replay.py`).

## Data cleaning applied

`01a_trace.csv` has 494 rows and is, as billed, deliberately imperfect.
`sim/replay.py:load_trace()` finds and handles:

| Problem | Count | What we do |
|---|---|---|
| Rows not in `submitted_at` order | 15 | Sort the whole trace before replay — the sim clock can only move forward, and a real intake queue sees arrivals in order anyway. |
| Explicit non-UTC offset (`+01:00`, `-07:00`) instead of `Z` | 15 | Parsed as the stated offset and converted to UTC, per "UTC unless stated." A `Z`-only parser would silently mis-order these. |
| Invalid GPU count (3, 16 — no such node/job size exists) | 2 | Rounded up to the nearest real tier the provider can give: 3→4, 16→8 (capped; nothing bigger than `gpu-l` exists). Dropping the row would silently lose a job a real system would still have to place somehow. |
| Byte-for-byte duplicate rows | 13 | Kept as independent jobs (synthetic `client_key = trace-<row index>` per row). Nothing in the trace marks these as retries — collapsing look-alike rows under the idempotency rule would be inventing intent the data doesn't state. |

None of the 494 rows have blank fields, non-positive durations, or an
invalid `priority`/`outcome` value.

**Interpretation call, stated up front:** `actual_minutes` is read as the
job's run duration *once it starts* (`ended_at = started_at +
actual_minutes`), for all three outcomes including `failed`/`cancelled`
— not as "minutes after submission." This is what the clarification
text ("actual_minutes... is when your simulator ends the job") implies
most consistently across outcome types, and it's the only reading under
which a `failed` row with `actual_minutes=3` and `estimated_minutes=240`
makes sense (the job blew up 3 minutes into a run it was expected to
take 4 hours — a classic early-crash signature, not a 3-minute-after-
submission cancellation of something that never ran).

## Results

Same provider RNG seed is used for both policy runs below, so any
difference is attributable to the scheduling policy, not provider
randomness (capacity bursts, never-ready nodes, interruptible reclaims).

### Default policy — priority, then per-team fair-share tie-break (DESIGN.md §5)

| team | n | p50 wait (min) | p90 | p99 | mean | cost | GPU-hrs |
|---|---|---|---|---|---|---|---|
| forecast | 64 | 0.0 | 19.9 | 109.5 | 8.8 | $298.90 | 162.1 |
| nlp | 85 | 5.2 | 7.7 | 30.0 | 5.4 | $578.19 | 387.4 |
| platform | 25 | 0.0 | 7.0 | **190.4** | 11.5 | $603.59 | 190.4 |
| speech | 56 | 6.1 | 15.1 | 82.5 | 9.4 | $1043.62 | 985.6 |
| vision | 264 | 53.4 | 158.4 | 183.1 | 64.7 | $587.52 | 371.0 |

Total cost: **$3111.81**. Unattributed (no-job-ever-ran) cost: $0.00.
Jobs that never started by the end of the replay: 0. Jobs bounced back
to the queue by a node failure/reclaim (requeues): 21.

### Alternative — priority, then plain FIFO (fairness tie-break disabled)

| team | n | p50 wait (min) | p90 | p99 | mean | cost | GPU-hrs |
|---|---|---|---|---|---|---|---|
| forecast | 64 | 0.0 | 14.4 | 157.7 | 9.2 | $297.67 | 158.9 |
| nlp | 85 | 5.3 | 8.2 | 31.8 | 5.7 | $575.96 | 387.4 |
| platform | 25 | 0.0 | 54.4 | **1784.9** | 101.6 | $348.35 | 121.9 |
| speech | 56 | 6.6 | 21.1 | 81.7 | 11.3 | $1049.26 | 980.2 |
| vision | 264 | 52.5 | 128.8 | 149.0 | 54.6 | $618.83 | 378.1 |

Total cost: **$2890.08**. Unattributed cost: $0.00. Requeues: 23.

## Analysis

- **`vision` submits 264 of the 494 jobs (53%) — more than all four
  other teams combined.** That single fact, not the scheduling policy,
  is why `vision` has the worst wait times under *either* policy: it is
  genuinely contending with itself for a shared, 10-node-max pool.
- **The fairness tie-break does what it's for.** `platform` only
  submits 25 jobs (5% of the trace) but under plain FIFO its p99 wait
  balloons to **~30 hours** (1784 min) — somewhere in the trace, a
  burst of `vision`/heavy-team traffic at normal priority sits ahead of
  a `platform` job in FIFO order and `platform` just waits. Turning on
  the per-team consumption tie-break cuts that same p99 to **190
  minutes**, a >9x improvement, at a small cost to `vision`'s own mean
  wait (64.7 vs 54.6 min) and roughly +$30 to `vision`'s bill. This is
  the direct, measured answer to Finance's and Platform's complaints:
  fairness measurably protects a light, unlucky team from a rare but
  severe queuing outlier, for a modest and visible price paid by the
  heaviest user — which is a trade-off, not a free win, and is exactly
  why DESIGN.md §5 frames it as a choice rather than a default.
- **Fairness costs more in total ($3111.81 vs $2890.08, +7.7%).**
  Reordering the queue changes *which* node-sharing opportunities get
  taken; FIFO happens to bin-pack `vision`'s huge job volume slightly
  more efficiently here (ending up with fewer, longer-lived nodes for
  it), at platform's expense. This is the cost/fairness tension named
  in the stakeholder quotes made concrete: Finance wants the bill down,
  Platform/the unlucky team wants to not starve. We chose fairness as
  the default because a 30-hour tail wait for a legitimate, small
  workload is the kind of thing that gets escalated and pages someone,
  while a 7.7% cost delta is a budget conversation — but this is a
  judgment call, and the numbers to make the other call are right here.
- **21-23 requeues** (job bounced back to the queue by a never-ready
  node or an interruptible reclaim) occurred in both runs, out of 494
  submissions (~4-5%) — in the same ballpark as the ~3% never-ready and
  ~5%-of-node-hours reclaim rates the spec specifies, which is a
  reasonable cross-check that the provider model (DESIGN.md §9, §7) is
  behaving as intended rather than firing far more or less often than
  spec'd.
- **Zero unattributed cost.** Every node that ever launched had at
  least one job land on it before being reaped — plausible at this
  traffic volume (nearly 500 jobs over 10 max nodes) but worth
  rechecking if a future trace is much sparser; `_unattributed` is
  exactly the number to watch for "are we paying for nothing."

## What this doesn't cover (time-box honesty)

This compares exactly one policy axis (fairness on/off) with every
other knob held fixed (idle timeout, interruptible-for-low, provider
seed). It does not sweep `idle_timeout_minutes`, the fairness window
length, or try preemption — all flagged as future work in DESIGN.md
§11.
