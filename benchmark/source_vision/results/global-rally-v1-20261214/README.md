# Global Rally Reconstruction V1 — 2026-12-14

Fixed one-sided 2+2 setup per docs/SETUP.md. Source-camera candidate
association and simulated device ray fitting remain separate. No reference
winner or score used in search. This is offline research on four nominated
intervals, not autonomous match segmentation or full-match reconstruction.

## Whole-window source search
Use all archived raw candidate pixels, not old top-12 bank, in calibrated
pair matching (8,397,556 candidate combinations; 269,974 pass geometry).
Two bounded global beams (32 and 64, different appearance weights) retain
alternative paths and explicit restart/gap states. Soft player proximity
and surface impulse alternatives affect association; no racket-head proof.
All candidates enter geometric pairing; beam pruning is explicit, search
is not exhaustive. Exact agreement between leading paths yields 460 new
pairs; one existing mono track must agree within 2 pixels before adding
an empty archive slot. 237 pairs retained (55/40/90/52). No overwrites.
Historical development marks #10/#12/#20: 54/113 correct before, 65/113
after, no wrong marks in either filtered archive. Not independent
generalization or accuracy proof for unmarked pairs. #5 has no such marks.
Graph availability recorded at whole-window raw-data availability;
not real-time inference, and selected mono tracks are offline evidence.
Actual compute latency and causal availability not certified.

## Global four-ray fitting
Existing optimizer now validates actual selected one-sided origins
rather than the old symmetric geometry. Legacy default in its API
preserved for historical tests; new runner explicitly passes mountSide=1.
Test top four alternatives per beam, deduplicate identical paths.
21 distinct histories, all use four nominal cameras over the interval,
no same-frame four-view triangulation. Fit selected ray paths without
passing exact source XYZ to global fitting. Retain player context,
competing contact histories and original monocular simulated bearings.
All 21 full-window fits rejected; 84/343 fragment fit attempts accepted
as conditional or ambiguous (repeated fragments across histories, not
84 independent events). Local contact candidates do not prove a rally.
Nominated intervals can include preparation/another attempt. No
independent racket head data or product pixel candidate bank.

## Original monocular gap alternatives
For 68 gaps of 80–650ms in agreed source paths, compare gravity-only
flight and single floor/net/wall impulses, using four stereo anchors
on each side and raw candidate pixels in the gap. Seven fragmented
anchor failures, 45 unsupported models, 15 conditional models and one
ambiguous model. Raw pixels selected against each model, not an
independent holdout; no additional measured XYZ exported. This is a
separate diagnostic lane, not yet a joint end-to-end optimizer.
A near-net model at 356.86–357.04s has nine supporting pixel proposals;
not a verified contact, winner or exact match to historical terminal.
No spin or actual 3D racket measurements.

## Full 07
219402 frames completed, source 39295->39532, ray frames
31194->31390, two-ray frames 14101->14195, MHT selections
10487->10559, unique candidates 1711->1713.
Zero confirmed points, official score null. Original score verification
unchanged. Full 07 uses the filtered offline source additions and
existing MHT; full-match global optimization not yet run.
No actual product video, calibrated mesh mask, independent full score.
Reproduce with global_rally_graph.py, global_rally_export.py,
global_rally_virtual.js, global_mono_gap.py, latest_mht_score.js.
Tests: test_global_rally_graph.py, test_rally_global.js,
one-sided-mount, ray-handoff, full-match-scoring, continuous-match-report.
