# Score closure V5 — 2026-12-15

Same one-sided 2+2 under-tape geometry and score rules. Aim: first
autonomously counted real game. No reference outcome used during inference.

## 1. Player observations
Actual Panasonic frames, first 30s. YOLOv8n full image at imgsz 640:
5Hz 27/150 four players, 26/150 two per half, 19/150 four linked;
10Hz 62/300, 59/300, 38/300 respectively. Frequency alone does not
improve the proportion of four linked tracks. Separately, imgsz 960
and native far crop, paired 5Hz comparison (150 frames):
100/150 two per half before crop, 125/150 after; 109/150 to 136/150
two far players; 29 extra detections, 16 over-four frames after merge.
Counts not independent identity/precision annotation. External
Panasonic viewpoint only, not product-camera performance. No full
match player stream replaced by these short experiments.

## 2. State closure
Reviewed parallel working-copy change for tracked service crossing:
an opposing flight exchange on the same attempt opens the score
flow; crossing alone or conflicting attempt ID does not. Regression
passed. New feedback from successful video estimate closes exactly
the matching advisory attempt; records outcome_linked_candidate with
conditional winner and does not certify identity or score. Six-point
synthetic game produces six matching closures. Missing observation
is still not a terminal event.

## 3. Mixed bearings
mixed-bounce-fit.js fits a piecewise gravity arc directly to the
measured mono/stereo bearings with floor plane constraint, held-out
observations, free-flight and unconstrained kink comparisons. Two
same-side candidates must agree with one continuous intermediate
ballistic arc; no depth from a predicted observation, no certified
identity. Last 260/220ms windows, no gap >65ms inside the support;
a mixed episode can combine a mixed first bounce and all-stereo
second bounce. Both halves pass alternating mono/stereo controls,
gap and free flight negatives. Opt-in mixedBounceScore routes cues
to the existing preliminary score flow. Ten original deterministic
double-bounce controls: ideal 10/10, original nominal 5/10, mixed
nominal 6/10. No parameter or hardware geometry change. Same fixtures
used in development; not held-out accuracy. No point inferred merely
from loss of the ball.

## 4. Journal / display
The provisional scoreboard now records estimates and explicit
unresolved episode placeholders; replays chronological prefix and
retains later estimates behind the first blocker. Explicit late
estimate for the same ID/ball association may replace a placeholder
without crossing another event. Conflict, duplicate, ambiguous order
and disconnect safeguards retained. Exact synthetic regression:
0–15, missing A, later B held, repaired 15–30, three awards once.
No automatic evidence producer for such repairs yet. Estimated
journal and strict/ordinary certified lane remain isolated. Unknown
start/teams and side mapping remain blockers. This is not permission
to invent a winner, mark a hypothesis as independent sensor proof,
or present preliminary score as official.

## 07 replay
Full replay final mixed fit, before outcome feedback/journal refactor: 219402 frames, 39566 source positions, 31603 ray frames, 10426 selected. Elapsed 225.30s. Mixed fit counts {'scans': 2866, 'bounces': 0, 'doubleBounce': 0, 'gaps': 3526}. Automatic flow counts {'frames': 219402, 'exchangeStarts': 40, 'scans': 222, 'netFits': 0, 'monoFits': 0, 'monoEstimates': 0, 'doubleBounceEstimates': 0, 'doubleBounceRejected': 0, 'monoContinuationFrames': 18, 'floorMissing': 0, 'contradictions': 0, 'estimates': 0, 'reviews': 40}. No counted point, unknown start/teams. No new source images in this replay. The final feedback and journal changes are tested separately, not claimed as a fresh end-to-end full-archive run. No independent complete reference. First real game remains unmet.
