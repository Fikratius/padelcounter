# SWOOSH live integration audit, 2026-12-16

## Scope and reproducibility
Same four PARI PADEL windows (21 reference points), same local candidate
files, clock 500ms, one-sided under-tape 2+2 optics unchanged.
Run `PARI_TRACE=1 PARI_RECOVERY=0 node benchmark/source_vision/pari_mono_rig_pilot.js OUT primary.json next.json control.json holdout.json` for baseline and repeat with PARI_RECOVERY=1 for integrated.
Input files are local, not included. Outputs and per-frame compressed
journals here. No reference scores consumed by either lane. 15,793
frames, 527s nominal, not all 182,541 frames.

## Actual call-path audit
- Continuous MHT calls physical IMM branches (not the whole IMM
  tracker), retains stereo seeds and propagates competing paths.
- Neural candidate scoring/appearance bank are supported by MHT,
  but no appearance scores/descriptors are in PARI simulated rays.
  MHT neuralCues=0, embeddingCues=0. No image inference is claimed.
- Whole IMM with temporal-ray fitting and depth mixture, standalone
  gravity mono fit, and fixed-lag smoother previously existed outside
  live-runtime. Recovery lane now invokes them on the same clock/rays.
- MHT selection used to reach segmentation but other detectors saw
  only the raw candidate set. Experimental routing selects measured
  MHT-associated rays when unambiguous and all competing candidates
  on the same side. Conflicting-side candidate sets remain intact.
- Recovery may support continuity of an already active advisory
  attempt with a matching measured mono ray and recent anchor. It
  cannot manufacture stereo, strike, crossing, player ID or winner.
  Fixed-lag contact hypotheses remain advisory and traced.
- Net-motion proposal opt-in enabled in integrated replay. Net/end,
  serve, racket, terminal and mixed-bounce cues already run.
- Player identity/appearance, pose and racket head input were absent
  for PARI. Position-only source camera cannot supply product-camera
  pixels. No automated verified-event producer is connected.
- Active search, retrospective pixels, source neural prior and
  cross-camera ReID request paths require actual source image evidence
  and calibration; not activated merely by enabling an option.
- Match start and side-to-team binding require setup/evidence.
  Do not remove independent sensor proof or score continuity gates.
  These gates do not explain zero candidate exchanges in this run.

## Executed A/B
| Metric | Baseline | Integrated |
| --- | ---: | ---: |
| Input frames | 15793 | 15793 |
| No accepted source 3D fit | 15724 | 15724 |
| Fit not available by deadline | 13 | 13 |
| Frame with qualified virtual rays | 56 | 56 |
| Submitted / clock accepted rays | 87 | 87 |
| MHT admissible rays | 87 | 87 |
| MHT stereo pairs | 30 | 30 |
| MHT selected frames | 38 | 38 |
| IMM hypothesis frames | not run | 48 |
| IMM ambiguous frames | not run | 17 |
| IMM mono/weak/temporal frames | not run | 1 |
| Mono fit scans / accepted | not run | 3 / 0 |
| Fixed-lag attempts | not run | 0 |
| Player/racket/pose frames | 0 | 0 |
| Exchange starts / estimates / verified points | 0 | 0 |

No gain in real scoring. Missing 3D source support is upstream of the
score gate. The 48 IMM frames are hypotheses, not certified observations
or 48 extra points. No fixed-lag qualifying anchor sequence in these
windows. Full score unknown. Actual reference final score remains
4-6,6-2,1-6 for guests 1/3; cannot be compared pointwise for full match.

## Tests
New recovery-lane.test.js: same-side association, opposing-side veto,
runtime trace conservation, IMM model outputs, bounded fixed-lag
recovery (8 positions on synthetic control), standalone mono module
invocation, no certified score. Test also accepts explicit depth
ambiguity rather than forcing a mono position.
Existing PARI clock, automatic score, rally segmentation, live ordinary
flow and live-runtime tests passed on MacBook. Default production mode
unchanged; integratedRecovery is opt-in until full independent match
validation. Source candidate and calibration quality are unverified;
no real sensor imagery or player occlusion in this PARI pilot.
