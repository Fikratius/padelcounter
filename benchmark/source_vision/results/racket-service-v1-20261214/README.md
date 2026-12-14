# Racket / service evidence V1 — 2026-12-14

Fixed one-sided 2+2 setup, no physical camera or score certification.
Raw Panasonic native-resolution player crops, YOLOv8n COCO tennis-racket
proxy and YOLOv8n-pose (Ultralytics public v8.3.0 weights); detector
does not receive ball location. MPS issued a pose-backend warning;
no CPU A/B or independent keypoint annotation yet. Five nominated
development clips, 25Hz: 135 frames, pose 133, hips+ankles with
confidence >=.5 in 131, racket proposals 80, archive ball pixels 63.
Racket rectangle overlap and wrist proximity alone are not contact.
High-score racket proximity at 61.80 and 63.98 seconds; only the
second has sustained relative wrist motion. Sampled original crop
inspection supports preparation at first and visible swing at second.
Pose swing is normalized by projected torso length, three consecutive
speed samples >=4 torso lengths/sec (development threshold).
No sustained motion in prep or departure_100; two wrist cues around
63.82–64.06, two at 66.80–67.20, one at 177.72–177.84.
These are advisory motion cues, not strike times or independent test
accuracy. The old 177.6 cue may precede the swing. No actual product
pose/racket detector tested; 2D hips/ankles are not measured 3D waist,
ground contact or service-line clearance.

Live racket audit: seven contiguous measured ray-pair positions, separate
gravity-corrected arcs, conservative slope-error calculation, court
surface exclusion, and measured racket-head plane/radial compatibility
with explicit time/owner alternatives. The simulated stereo sigma is
not a certified bound. A generic player or racket box cannot stand
in for a measured head. Missing head or conflicting owners prevents
confirmation. All outputs advisory. Physical head measurement and
independent ball identity still required.

Full 07 causal-clock replay 219402 frames / same 39532 source positions,
350ms assumed playout. Racket audit tested 1344 seven-position windows:
1138 inconsistent arcs, 205 unresolved impulse, one impulse-only
candidate at 2186.10 s (8.66m/s delta-v, heuristic lower 7.29m/s),
missing measured head. Zero confirmed contacts or real points.
Four preliminary service departures unchanged. The full runtime
replay was before insertion of the pose cue adapter; actual external
pose crop test separate, not product-camera pose input. Timing excludes
image detection, network, display, and actual pose processing. Full
runtime retained earlier advisory graphs, not a score.
FIP 2026 Rule 6.2: require explicit preHitBallInBox in addition to
preHitBounceLegal. Rule 6.1/6.3/6.4: foot position, line clearance,
actual waist height, at least one foot grounded. Interval geometry
returns unknown when intervals overlap or continuous coverage missing.
No universal fixed waist height used in the legal service checker.
Old heuristic 1.35m in departure proposal remains an unvalidated
candidate gate, not a legal decision. No automatic observation
certificate created. Updated synthetic fixtures only to supply
the new observed predicate.
Official FIP source: https://www.padelfip.com/wp-content/uploads/2025/12/FIP_Rules-of-Padel.pdf
Rules 6–9, PDF pages 15–16.

Reproduce service_pose_racket_probe.py, service_swing_audit.js,
live_runtime_replay.js. Tests: pose-swing, live-racket-contact,
live-runtime, FIP service, contact-verification, full-match-scoring,
match-intelligence, match-history, physical-path, padel-special-shots.
No changes to default mount or score gate except new mandatory service fact.
