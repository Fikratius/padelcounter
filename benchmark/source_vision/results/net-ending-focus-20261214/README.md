# Score integration / net-ending focus — 2026-12-14

Scope: unchanged one-sided 2+2 SETUP.md. Tested existing in-progress local
segmentation and ordinary-journal edits without overwriting them.
The branch HEAD at start was 32f87c4; local concurrent changes were not
part of that commit. Do not treat this report as a replay of clean HEAD.

## State and cadence

9745 archived player samples, 9744 intervals: 8283 of 500ms, 8284
longer than 350ms (85.02%), none longer than 650ms. Separate causal
direct-ray replay across all 219402 frames uses the working-copy
segmentation, existing serve, proposal-mode ending and bounce cues.
No MHT selected path passed to segmentation in this comparison.
Both 350ms and 650ms player gap limits yield 39 rally start candidates,
45 exchange candidates, 19 linked and 275 unlinked ending candidates,
4 serve attempts, 192 mono support candidates, 47 tracking gaps.
650ms adds one pause candidate. Neither establishes confirmed outcomes.
Cadence matters for player context but not sufficient for score.

Actual Panasonic image A/B on 350–358s: independent retracking from
same YOLOv8n detections. 5Hz: 18/40 four players, 17/40 two per half,
14/40 all four linked. 10Hz: 40/80,39/80,24/80 respectively.
Eight seconds only, external camera, not validated player identity.
80 detections in 14.58s including decode on MacBook, MPS NMS fallback.

## Net ending focus

New standalone net-ending-fit.js fits approach and descending post-net
arcs to measured bearings with fixed net plane, compares free flight
and unconstrained kink, holds out interleaved rays. Allows alternating
monocular views. Predicted own-side floor remains explicitly unobserved.
Synthetic tests both halves, alternating mono and free flight pass.
No automatic promotion to ordinary outcome. Full-clock scan on 47
deduplicated existing MHT net seeds: zero accepted net-drop hypotheses.
Separate retrospective windows +/-0.75s about four historical terminals
(not autonomous selection): #2 13 ray frames (4 mono/9 stereo),
#12 25 (9/16), #20 29 (29/0), #52 32 (13/19). No accepted fit.
These counts are from a wider window and last-available player geometry,
not the clipped historical coverage report. Failed fit does not
establish absence of actual contact. No winner, no certified score.

## Journal regression

Existing in-progress ordinary-journal tests and new exact user scenario
net-score-recovery.test.js pass: B wins, missing A, later B queued,
score held 0–15 with stale flag; after A evidence, replay 15–30, three
points once each. Synthetic verified input; missing-point recognition
and evidence production are still required. No independent complete
real match reference. No real full game counted.

Reproduce net_ending_focus.js and net-ending-fit.test.js, and
player_cadence_ab.py on original Panasonic. Full-clock audit does not
rerun MHT; no claim of end-to-end live latency or physical camera quality.
The separate working-copy changes and new diagnostics remain uncommitted
to avoid interfering with concurrent editing.
