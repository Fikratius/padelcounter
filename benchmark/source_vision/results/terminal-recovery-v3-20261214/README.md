# Terminal observation recovery V3 — 2026-12-14

Goal unchanged: first real automatically scored game, one-sided 2+2 rig.
No rule or optics changes. The first 90s and short development intervals
are nominated tests, not a verified first game boundary. No reference
winner or pixel coordinate used for recovery or live inference.

## State defects
Default playerMaxGap now .65s in both direct segmentation construction
and live runtime; archived 500ms cadence retains context. Regression
contrasts the legacy 350ms gate. No interpolation of player positions.
Point-ending proposal mode already independent of mandatory stopping.
An active advisory exchange can retain support from short-interval
direct stereo motion, even without another recognized opposite-side
departure. New separate lastSupport clock, not a new strike time.
Six-second synthetic movement control stays active, then unresolved
review after loss. This does not certify ball identity or continuous
match coverage. Automatic estimated display exists; ordinary verified
journal still requires start/team and local outcome evidence. No
promotion of model output to independent verified sensor.

## Source recovery
causal_pixel_recovery.py: actual archived scored pixel banks, nominal
clock mapping and original capture timestamps in asynchronous flight
fit. Two fits use different held-out anchor pairs; choose only stable
unique raw pixels and triangulate with model-assisted time compensation.
All available anchor/raw readiness bounded by target +350ms. This is a
clock-model diagnostic, not measured compute timing. 29 new pairs in
first 90s; none in #12,20,52 terminal intervals. Never fill from a
model-only predicted position. No independent ball identity certificate.

native_terminal_pixels.py: decoded 842 original Panasonic 3626x1960
frames across seven nominated windows. Native motion/color/contrast
candidate bank 50550 proposals, 25227 more than 1.5px from archived
proposals. With selected GoPro tracks, 11 offline candidate pairs;
these full-window selections are NOT used in live replay. In #20 only
9/111 frames have selected GoPro pixel at paired time. Historical
Panasonic marks within 5 calibration pixels: #12 17/28 ->18/28,
#20 20/22 ->22/22, #52 14/15 ->14/15. Candidate availability, not
selected trajectory accuracy or real SWOOSH camera images.

native_raw_refusion.py: all archived raw GoPro proposals paired with
new native Panasonic candidates. Short 160ms core, 140ms context,
350ms max availability. Require two beam widths agree, at least two
existing anchor pairs in fragment, only fill empty source frames.
Five additional pairs (#1,3,5,12,52); zero #2,20. Historical marks
in #12,20,52: baseline 75 correct, 0 wrong, 49 missing; final 76
correct, 0 wrong, 48 missing (marks cover development intervals,
not full frame count). The added GoPro mark in #52 is not a verified
terminal contact. No new GoPro image decoding. No score reference used
during selection.

## Full 07
All 219402 frames / 4388.04s, nominal one-sided projection, assumed
350ms playout, no future-ready observations admitted. Initial baseline
39532 source positions, 31574 ray frames, 10415 selected, 39 exchange
start candidates. Async pair recovery 39561 / 31599 / 10425 / 40,
218 net scans, no accepted fit. Final native refusion + state fixes:
39566 source, 31603 ray frames, 10426 selected, 40 exchange starts,
221 net scans, zero fits, zero estimates, 40 reviews. Real official
score null; estimated score unknown and stale. 107.19s archive replay,
not full image inference, network or display latency. Neither first
real game nor physical camera performance established.
No complete independent match reference; all eight historical
outcomes still unresolved. #20 near contact, e.g. 356.58–356.74s:
source positions exist but neither camera of the relevant half
returns a qualified ray under nominal geometry; later sparse
monocular observations insufficient. This is model-based visibility,
not empirical device evidence.

Reproduce the three Python scripts with paths documented in their CLI,
then live_runtime_replay.js <updated-archive> <players> <out> optimistic
mono. Existing synthetic score path, cadence, sustained movement,
ordinary journal, missing-point repair and one-sided geometry
regressions passed. Do not equate adding candidate positions with
a successful autonomous game.
