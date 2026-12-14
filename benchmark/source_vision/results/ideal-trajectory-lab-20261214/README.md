# Ideal trajectory optical isolation lab
2026-12-14. No Panasonic/GoPro reconstruction is used. 4 deterministic
ballistic rally patterns (net, direct opponent end glass, double bounce,
own-glass failed contrapared), 3 lateral placements, 50 and 100Hz;
24 runs. Synthetic terminal rebound tail 160ms for post-impact evidence.
Stationary player cylinders near known server/receiver positions; not
real motion or pixel rendering. Gravity arcs are prescribed from
endpoints, not a fully validated ball/material simulator.

Fixed existing four 2+2 under-net virtual cameras, 1280x800, 12cm baseline,
76cm height, +/-25deg yaw. Same projection/mesh/occlusion/4px and 60%
visible-fraction gates as archived replay. Camera IDs are mapped to
canonical MHT IDs exactly as production benchmark does; first adapter
attempt incorrectly rejected all rays, corrected before final report.
Every generated input ray admitted by tracker checked. No exact XYZ or
truth contact passed to MHT, only quantized projected ray measurements.
No real sensor noise, rolling shutter, motion blur, false detections,
actual image model or actual measured camera calibration. Geometry
upper bound, not a hardware performance claim.

50Hz (1449 samples): geometric any 1288; with size/fraction no players
1126; with stationary players 1116; usable stereo 697, all within 25cm;
MHT selects 803, of those 713 within 25cm. 415 mono frames, MHT selects
250 of them, 187 within 25cm. Longest fully blind interval .70s, longest
stereo gap 1.32s. 100Hz (2886 samples): geometric 2593, qualified 2246,
usable stereo 1391, MHT selects 1597, 1398 within 25cm. 848 mono frames,
513 selected, 372 within 25cm. Longest blind .70s, stereo gap 1.27s.
Intervals count consecutive sampled frames, not measured physical time.

Truth-event rule control all 12/12 correct each rate. Existing
three-position contact detector on exact coordinates 42/45 events,
9/12 counterfactual winners. New local multi-sample velocity fitting
on exact coordinates 45/45, 12/12 counterfactual winners at both rates.
The counterfactual evaluator assumes known near-side service start,
legal service/return and complete context; it checks candidate first
bounce within service box and maps subsequent events into rules.
Not an autonomous serve detector, not verified evidence or official score.
Camera-derived direct stereo contact fit: 9/45 at 50Hz, 10/45 at 100Hz,
false candidates 1/0 vs 9/144 in three-point estimator. False counts
are candidate records, not independent false events. Camera-derived
conditional winners 0/12 each rate. Original MHT contact detector
5/45 at 50Hz and 13/45 at 100Hz. No new method deployed by default.

Conclusion: PADELVIC reconstruction is a significant upstream limitation,
but removing it is insufficient for full optical event recognition.
Nominal optics/size gate and downstream depth/impulse logic both matter.
Do not infer that the physical product must fail, or that more FPS alone
solves the gaps. Need angle/size gate and actual optical image calibration,
near-net coverage and monocular ray-based contact verification; test on
held-out synthetic trajectories and real 2+2 sensor videos. Roster,
racket-head pixels and actual service legality not tested here.
No new replay of the actual match; previous real score remains null.
