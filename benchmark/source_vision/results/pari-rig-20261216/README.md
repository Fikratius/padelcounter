# PARI PADEL nominal 2+2 rig pilot — 2026-12-16

Original recording 1920x1080, 30 Hz, 182541 frames, duration 6084.7 s.
Final reference is read visually from the actual embedded scoreboard and
stored separately in reference-score.json. It never enters inference.
This is not a full point ledger.

Nominal one-sided rig follows one-sided-mount-20261214/README.md:
4 cameras, 2+2, 1280x800, 110x90 FOV, 0.12m baseline, 0.76m height,
+/-25deg yaw, assumed 15mm through-mesh and 75mm direct pupil offsets.
No hardware redesign. Unknown player positions mean the projection is
an optimistic geometry lane with no player occlusion, not actual imagery.

Experimental monocular source calibration uses 11 visually marked court
landmarks from a 1152x648 still, scaled to 960x540. World coordinates
(width,length,height) in metres:
(0,3.05,0),(10,3.05,0),(5,3.05,0),(0,16.95,0),(10,16.95,0),
(5,16.95,0),(0,10,.92),(10,10,.92),(5,10,.88),(0,20,0),(10,20,0).
Approximate image landmarks in original still:
(140,425),(965,400),(557,416),(409,100),(687,97),(551,98),
(340,142),(760,134),(553,139),(425,79),(670,78).
Pinhole fit fixes principal point at image center, square pixels, zero
distortion; fitted f=355.267px, in-sample landmark RMS 4.794px. Not a
validated calibration; visible boundary landmarks may be inaccurate.

Uses pre-existing source pixel candidates from four disjoint/adjacent
windows (primary, next, control, holdout) on the Mac. No new pixel
inference outside those 527 nominal seconds, no audio, no scoreboard
inputs. Greedy one-to-one image track proposals, fixed gravity fits,
held-out frames, physical bounds and alternative +/-25% depth fits.
Thresholds are development heuristics, not calibrated detection
accuracy. Ambiguous source depth/competing tracks are rejected. Only
accepted conditional hypotheses are projected into the existing 2+2
geometry. Actual fit completion determines availability, with assumed
900ms playout; no fabricated gap measurements. Conditional projection
uses existing simulated input-ray interface, not a sensor certificate.
Unknown team mapping and match start are not silently filled.

| Clip | source samples | held-out pass | ambiguous depth | fit pass | ray frames | stereo | estimated awards |
|---|---:|---:|---:|---:|---:|---:|---:|
| primary | 3296 | 18 | 17 | 1 | 18 | 18 | 0 |
| next | 3836 | 25 | 25 | 0 | 0 | 0 | 0 |
| control | 3265 | 17 | 16 | 1 | 15 | 10 | 0 |
| holdout | 5396 | 14 | 12 | 2 | 35 | 12 | 0 |
| total | 15793 | 74 | 70 | 4 | 68 | 40 | 0 |

2324 image-track windows examined, 213 physically plausible fits,
69 frames with selected source hypotheses. No verified ball identity,
no exchange starts, no confirmed score. Full match criterion unmet.
Earlier direct end-court estimates matched 9/21 points on these four
windows (4/4,0/6,5/5,0/6); that is a different observation channel and
cannot be described as performance of the 2+2 device.

Synthetic exact ballistic projection/inversion, stationary rejection,
scoreboard mask and nominal geometry unit checks passed. No new
production engine modifications. Full continuous source reconstruction,
player occlusion, roster/side changes and independent point-by-point
ground truth remain necessary. Final score comparison: reference 4-6,
6-2,1-6 for guests 1/3; SWOOSH unknown, not 0-0.

Reproduce from repository root with locally available candidate data:
node tests/pari-mono-rig-pilot.test.js
node benchmark/source_vision/pari_mono_rig_pilot.js /tmp/pari-pilot.json \
  /path/to/primary.json /path/to/next.json /path/to/control.json /path/to/holdout.json

Raw match video and source candidate files are not uploaded here.

## Clock integration correction

The original pilot (pilot.json) used a 900ms watermark while
live-runtime requires watermark minus acquisition time <=500ms.
All 108 submitted virtual bearings were rejected before tracking.
Do not interpret the original zero-point result as a downstream
tracking or physical-model failure. Corrected adapter defaults to
500ms, retains fit-completion availability, and logs runtime metrics.
The 900ms setting remains available only to reproduce the bug.

Same four source windows, no scoring rules or optics changed:
- Legacy: 108 submitted, 108 late, 0 selected frames, 0 accepted graphs.
- Corrected: 87 submitted, 0 late, 38 selected frames (11 mono),
  4 accepted graph updates, zero exchange starts and zero awards.
- 21 bearings fail the stricter fit-availability deadline before
  submission. No historical measurements are made artificially timely.

The clock bug is fixed; insufficient and unverified monocular source
reconstruction remains the limiting factor. Team/start context is also
unverified, not silently initialized. No full match or hardware
accuracy claim. Original pilot report retained for provenance.
New A/B reports in clock-ab; regression test checks actual runtime
late-ray accounting at 900ms and 500ms.
