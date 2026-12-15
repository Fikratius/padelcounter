# Score closure V4 — 2026-12-15

Goal unchanged: first completely automatic real game, correct score after
every point. Four cameras in the existing one-sided 2+2 under-tape housing,
same nominal geometry and rules. No reference winners used in inference.

## ② Game state and terminal detection

The existing segmentation compatible-mono cue now extends an already
open advisory rally, without resetting the stereo depth anchor. The
automatic score flow also retains a local stereo-derived velocity and
checks actual subsequent mono bearings against a short gravity forecast.
Max anchor age 220ms; no propagation across court boundaries or the
net plane, no observed depth from the prediction, no new strike or
terminal contact inferred. Test: 11 fresh 20ms mono frames supported,
displaced bearings and expired anchor rejected. Continuous movement
and missing-point freeze controls remain valid.

## ③ Pure mono depth experiment

mono-flight-support.js independently fits one gravity arc to at least
eight timed single rays spanning .18–.50s, compares two disjoint
holdout schedules and checks metric uncertainty, physical plausibility,
and fit consistency. Ideal single-camera synthetic .48s trajectory
passes; discontinuity, short window and contradictory bearings fail.
No input XYZ used for depth fitting. Full archive 219402 frames:
1748 windows, 1746 depth/residual rejections, two holdout rejections,
zero accepted metric arcs. No new positions or point evidence exported.
Research-only module, not connected to scoring. Real noisy/fragmented
source projection is inadequate for this depth inference; no claim
about the physical camera's measured accuracy.

## ④ Double bounce to scoreboard

Existing terminal-bounce-cues now retains actual ray observation IDs
and intermediate ballistic arc residual. Opt-in doubleBounceScore
inside Live Runtime passes the cue to Automatic Score Flow. Requires an
open opposing-flight exchange, last departure opposite receiving half,
first bounce after last departure, two same-side bounces with continuous
arc, valid timing and observation provenance. Result remains a
video_estimate, not certified ball identity/coverage/serve or official
score. Net estimator unchanged; independent ordinary journal untouched.
The synthetic observation-to-display double bounce test passes; a gap
between bounces and incompatible receiving side both prevent awards.

A/B: ten deterministic double-bounce fragments at five x positions per
half, 10/10 expected winners with ideal rays, 5/10 with nominal optics.
All source frames have at least one nominal bearing, but the complete
stereo bounce sequence is missing or fails fit for five cases. No
hardware measurement or generalization claim.

Selected mixed nominal six-point development game: four repetitions of
previously working mono-net-drop fragment and two central double-bounce
fragments, four-camera nominal visibility, no actual people or image
detector, configured start/team mapping. No point winners supplied
to the runtime. All six estimates credited exactly once:
0–15, 15–15, 15–30, 30–30, 30–40, game 0–1. Expected side change
requires mapping afterwards. This is a deliberately selected positive
integration control, NOT a new pass of the unchanged six-net-point
benchmark or an independently sampled game. No ordinary verified point.
Previous nominal six-net test remains 4/6 conditional winners.

## Real full archive

Final full-clock replay, 219402 frames / 4388.04s, nominal projection
from the previous recovered archive, 350ms assumed playout. No new
image decoding or new source pairs. 39566 source positions, 31603 ray
frames, 10426 selected MHT positions. 40 exchange start candidates,
222 local net scans, 18 additional compatible mono continuation frames,
2251 bounce windows, two single-bounce candidates, zero double bounces,
zero net fits, zero ordinary or estimated points. 40 unresolved
episodes, unknown score and initial team mapping. Before anchor change:
221 net scans, otherwise same point outcome. Final replay elapsed
172.98s on MacBook, not measured physical end-to-end latency.
No complete independent match reference; no real game counted.
No claim of solving the decisive observation gaps.
Reproduce live_runtime_replay.js <archive> <players> <out> optimistic terminal,
mono_flight_support_audit.js, double_bounce_optics_ab.js, mixed_nominal_game.js,
tests/double-bounce-score.test.js and tests/mono-flight-support.test.js.
All relevant regression tests passed.
