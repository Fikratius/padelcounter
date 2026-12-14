# Live Runtime V1 — 2026-12-14

Purpose: integrate streaming research modules without promoting a predicted
ball, serve or conditional terminal into a verified point. Four independent
camera IDs and the mandatory one-sided mount per docs/SETUP.md retained.
Engine API createLiveRuntime. Frame acquisition time and monotonic
availability watermark explicit. Ray candidate IDs survive MHT association.
Only rays arriving inside the configured 200–500ms lag may influence
live tracking. Bounded recent frame ring and existing persistent MHT beam
carry. At periodic intervals refit several distinct measured association
paths against physical event-history alternatives with player/racket
context. Multiple plausible paths or unexamined path budget => ambiguous.
New graph estimates are model-derived, not additional measurements.
This is a sliding-window refit V1, not yet a full incremental factor
graph with marginalization or joint identity/serve optimization.
Full graph log and timing sample arrays are retained for these research
reports, so total process memory is not bounded for unlimited sessions.

Live scoreboard adapter reuses Match Intelligence, verified service facts
and terminal verification. Synthetic verified evidence input is a contract
test, not sensor proof. Vision cannot call submitVerified automatically.
Duplicate IDs idempotent, unavailable/unverified facts rejected, loss of
connection freezes score and restoration requires coverage review.
No automatic gap repair yet. Display is a state API only, not hardware.

## Full 07, streaming clock replay

219402 frames / 4388.04 s, 39532 reconstructed source positions.
One-sided plus rig. Latest available player sample at or before frame;
no nearest future sample. No physical video or inference on images.
Raw source reconstruction and player tracks themselves were obtained
offline; availability and player processing times are replay assumptions.
Actual real-time inference and hardware latency cannot be inferred.

- Archived nominal source delivery .25+.30=.55s, playout at .50s:
  all 45850 proposed rays / 31574 ray frames miss the deadline.
  This is a pipeline timestamp diagnostic, not measured network latency.
- Initial optimistic 500ms playout, assumed nominal delivery .10s
  while retaining stored pair availability: 670 rays excluded,
  10421 selected positions, 1992 mono selections, 246 accepted graph
  windows (196 ambiguous), no timely revisions.
- Conservative 350ms playout: 700 rays / 472 ray frames excluded,
  10415 selected, 1990 mono selections, 8777 graph updates,
  246 accepted windows, 241 ambiguous, 5 conditional fit,
  8531 insufficient or rejected. 3835 MHT observation-association
  revision records within .5s, zero measured graph correction records.
  Same point may have several revisions; not an accuracy metric.
  Max recent ring 51 frames; max retained MHT path entries 624.
  Elapsed replay 107.71s on MacBook, including archive read/project;
  push CPU p95 3.13ms, p99 6.79ms, max 79.59ms;
  periodic graph CPU p95 .60ms, p99 8.30ms, max 35.96ms.
  Does not include actual image acquisition, detector, network,
  synchronization, real display or full evidence production.

All lanes: zero confirmed real points, official score null, no verified
start/roster. Earlier offline full replay and this causal-clock run have
different ray counts because the latter uses last available player
positions rather than future nearest sample. Not an accuracy comparison.

## Causal service cues

Separate full-clock pass under same 350ms playout/nominal availability
assumptions: 269 departures tested, 265 lacking context, four candidate
departures at 61.70,66.86,100.62,177.60 s, each available about .39s later.
A candidate is not a legal service; no proof of complete pre-hit bounce,
height, feet, receiver readiness or ball identity. Known preparation
example at 61.70s remains a false/unresolved departure candidate.
No complete rally inferred. Cues integrated in live runtime after
timing runs; timing above excludes the new cue pass, which was run
separately across the same archive. No actual 3D racket measurements.

## Tests

Live runtime tests: bounded graph, late observation rejection,
synthetic verified point, duplicate protection, stale display,
unavailable facts, synthetic serve with causal player context
and unavailable future context rejection. Full-match synthetic
verified-input display test: 48 updates / 12 games / 2 sets,
side changes, no duplicate awards. Existing mount, global graph,
continuous match report and full match tests passed. No change
to scoring verification thresholds. Real automatic service/terminal
adapter, automatic court calibration, dispute/line calling and physical
display/embedded runtime remain P0/P1 work.

Reproduce current 350ms lane with live_runtime_replay.js (optimistic),
archived lane with archived mode, service audit with
live_serve_cues_replay.js. Initial 500ms lane is historical comparison
before conservative path-budget guard and before service cues;
current benchmark defaults to conservative 350ms playout.
