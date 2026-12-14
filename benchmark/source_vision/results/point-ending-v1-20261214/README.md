# Point Ending Detection V1 — 2026-12-14

Score is P0; no change to the four-camera one-sided SETUP.md.
A point ending requires more than ball disappearance, quiet players or
a net contact. First-service fault, let and continued play alternatives
remain explicit. Basic Rally Outcome Engine retains its independent
local-evidence input contract.

## Streaming detection
point-ending.js uses previous available measured stereo observations,
relative player tracklet speeds and quiet transition, with a .25s veto
window. Strict: at least three tracked players across both halves, peak
speed <=.8m/s, .6s quiet, recent ball motion and prior activity. Extended
experimental variant: two players across halves, <=1.2m/s, .4s quiet,
3s maximum motion age. Both use identical 350ms assumed playout and
same four virtual camera origins. No reference labels during inference.
Strict is current Live Runtime default; extended tested separately.
Cancellation counter includes subsequent ball motion and loss of quiet
context, not independently verified continuation. No automatic award.

Full-clock separate A/B: 219402 frames, 10857 adjacent moving stereo
pairs. Strict 5 retained candidates, 2 vetoes; extended 67 retained,
15 vetoes. Six extended candidates overlap an author interval end
within .5s of candidate interval; no matches for strict. Neither
finds any of eight historical terminal times, one-to-one matching.
40 extended candidates and 2 strict candidates fall in unlabeled
tail after 1052.22s. These are not verified precision estimates.
54 author intervals include attempts; only 8 historical physical-side
outcomes, #22 disputed. No full independent match reference.
All proposed boundaries have unknown winner. Actual score null.

## Physical terminal cue
terminal-bounce-cues.js tests seven adjacent measured stereo positions
with separate gravity-corrected arcs and plausible rebound near floor.
Second bounce candidate requires same-side continuous intermediate
ballistic arc; identity and live receiving context still unverified.
Heuristic sigma and tolerances are not calibrated sensor uncertainty.
2251 seven-position windows, 1151 continuity breaks, two candidate
ground bounces (717.16s and 2719.40s), zero double bounce candidates.
No confirmed contacts or points. Synthetic double-bounce positive,
gap veto, ball-loss negative, player transition and resumed motion
controls passed. Physical cue is advisory only.

## Terminal observability
Existing full replay diagnostic, eight historical endings, 382 frames:
185 source positions, 109 projected ray frames, 62 two-ray frames,
48 selected MHT positions. Windows clipped to author intervals;
not independent detection accuracy. No change to source reconstruction.
This is the bottleneck to address before adding more referee rules.

## Reproduction
point_ending_replay.js, point_ending_grade.js, tests/point-ending.test.js.
Both detectors wired into live-runtime.js. Full image inference,
physical device, actual latency and independent complete score remain
unverified. Separate full-clock replay does not by itself prove a
live camera-to-display pipeline. No reference winner used in inference.

## Integrated full 07
Final Live Runtime with both new detectors processed all 219402 frames
in 122.93s on MacBook, 350ms assumed playout. 10415 selected positions,
8777 graph updates, 246 accepted graph windows (241 ambiguous).
Strict ending and bounce counts exactly match separate A/B.
Push CPU p95 3.55ms, p99 7.77ms, max 136.89ms. This excludes real
image inference/network/physical display, not end-to-end live latency.
Ordinary score state unknown start or teams; zero resolved points.
Full independent match score unavailable. No claim of successful scoring.
