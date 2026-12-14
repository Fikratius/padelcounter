# Optics and ray recovery — 2026-12-14
All changes are experimental. Fixed four-view 2+2 under-net architecture.
No new physical hardware, no actual B0224 images, no certified score.

## Optics
Parametric pinhole ray model matches prior baseline (1449 samples,
1116 qualified any, 697 usable stereo). 1080 combinations of face
position, baseline, yaw, pitch, FOV and minimum apparent diameter.
With only face position changed from -45mm to +45mm relative to
the observed half: 1258 any, 789 stereo, 287/363 contact-window
samples with any ray (previous 214/363), blind gap .46s vs .70s.
Proposed lens placement needs housing/mesh mechanical validation.
A high-scoring wide baseline/narrow overlap variant loses near-net
coverage. Do not choose it or alter default geometry.

Independent spatial grid: 780 points, 104 at ball-center distance
32.5mm from net and below tape. Refined 1134 combinations. Compact
12cm/35deg/110deg/face +15mm model observes 668/780 and 88/104 at net
vs 220/780 and 0/104 baseline. No usable stereo exactly at net in
either model. No housing, deformed net or moving people in grid.
Additional eight-rally test (offsets -.4,1.2) favors baseline:
26/30 contacts, 5/8 conditional winners vs compact 22/30, 3/8.
Compact false candidate 1, baseline 0. No selected production geometry.

## Ray contacts and mono
New local two-arc bearing fit competes free, unconstrained kink, and
surface-constrained impacts. Frames withheld from fitting are used
for rejection; threshold and model choice are still development
tests, not an independent sensor certificate. Racket proposal uses
player proximity, not measured racket contact. Tested with separate
lateral offsets -.8,+.8, eight synthetic rallies, 30 events:
base 22/30, 3/8 conditional winners, 0 wrong; exterior face 25/30,
5/8, 0 wrong; 24cm baseline and assumed 3px gate 26/30, 6/8, 0 wrong.
No independent autonomous service/identity/coverage; conditional
evaluator assumes known start and legal service/return. Do not award
points from these hypotheses.
Temporal metric flight fits in mono frames: base 53 accepted/53 within
25cm using two origins across time. Separate pure-single-origin
ideal gravity arcs: 20/20,12/12,18/18 within25cm, out of 93 input rays.
No impacts in these smooth-flight controls. No real calibration,
spin, drag or pixel noise; gravity-based scale may be ill-conditioned.
Real archive targeted contact and mono scans on nine windows did not
produce robust verified contacts or mono positions. Source reconstruction
sparse and uncertain; no score witness.

## Small ball
New optional scale-bank matched filter shares existing temporal
proposal bank, three Gaussian scales with penalty. 192 synthetic
positive sequences plus paired negative controls, 9 frames, 100Hz,
1.5–4px Gaussian FWHM, 2 contrasts, moving and static clutter.
Existing vs bank correct totals: 1.5px 19/48 vs 9/48; 2px 37/48 vs
35/48; 3px 41/48 vs 39/48; 4px 35/48 vs 43/48. Total 132 vs126
correct, wrong 1 vs2, negative detections 0 in both. This version
does not improve sub-4px; keep existing default. Not real sensor
accuracy, true small-ball capture remains open.

## PADELVIC and full 07
Full original-source archive 39139 positions; simulated base 27981
any, 11409 usable stereo. Exterior face 31686 any,13661 usable stereo;
near-net usable stereo 133->108. Wide baseline/3px 28589 usable stereo
but near-net any 2127->626. These are counts on imperfect source proxy,
not physical ground truth. Raw stereo pair count and gated usable
stereo count are different metrics.

Targeted two-width stereo recovery + at least one selected original
mono support in #10 and #20 fills 70 and 53 empty pairs. No added
errors or additional correct historical marks on filtered lanes
(6/18 and 21/44 correct before and after). Not independently validated
new positions. Full 07 on recovered source, original geometry:
219402 frames, source 39139->39262, ray frames 27980->28080, two-ray
frames 11920->11951, selected 9189->9211, candidates 1648->1655.
Zero confirmed points, score null. New direct-ray scan in #10 proposed
net at 154.30 and154.716s, not the user-described terminal rear-glass
contact. Retain as disputed candidates; cannot certify either. #20
still no net or terminal detection. No manual outcome used for inference.
Separate alternate-geometry projection over full recovered archive
completed; not a new MHT run with alternate cameras. Never call unknown
score 0:0.

Reproducible scripts: optics_parameter_lab, compact_net_grid_lab,
ray_contact_lab, compact_extra_ab, optics_real_archive_ab,
sub4_pixel_bank_ab. Existing first_point_recovery, pair_filter, export
and latest_mht_score used for P1 and full 07. Regression tests passed.
No changes to default tracker geometry, scoring or pixel thresholds.
