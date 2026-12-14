# Backward 03 -> 02 -> 07: mono recovery iterations
Fixed four 2+2 under-net virtual cameras. No actual product pixels, no
winner labels in tracking. All tests are offline research.

54 terminal windows, 8150 frame instances, 871 mono frames: basic IMM
retains 50 mono hypotheses; temporal + extended age 72; mixture 81,
with 59 ambiguous depth states. Single-camera gravity and fixed-lag
recovery accept no positions. Synthetic exact ray controls pass;
real simulated-source coverage is inadequate. No independent 3D truth.
Point 20: 28 qualified mono frames, zero stereo. Even granting all
geometrically visible sub-threshold projections gives nine weak stereo
pairs but zero strong pairs. Multi-ray bootstrap yields no accepted
fit. This is a geometric scenario, not a sensor detector experiment.

Continuity filter: max speed 45 m/s plus 0.30 m slack, max gap 0.12 s,
minimum 5 samples, median bounded neural logit >= 0. On 10/20 removes
25 of 94 previously added pairs. Historical mark correctness 27/6/29
-> 27/0/35. Full merged source journal 89/6/106 -> 89/0/112.
This is development data, not proof of no false detections. In 10 the
terminal window loses all virtual rays after rejecting false fragments.
No baseline source observations removed.

Window duration A/B, 10/20/17, archived candidate readiness:
0.40s -> max 0.30s availability lag; 0.64s -> 0.42s; 0.96s -> 0.58s.
After continuity filter: 22/0/59, 23/0/58, 26/0/55 correct/wrong/missing
respectively (81 marks). Point 17 unresolved. No wall-clock compute
measurement and no change to the full replay's 0.55s minimum delay.
Full replay uses filtered original whole-window associations, not the
short-window variants, which remain separate experiments.

Full replay 219402 frames, source pairs 39037 -> 39012, ray frames
27952 -> 27935, stereo 11902 unchanged, selected 9159 unchanged.
Zero confirmed points; score null, not 0:0. Roster/start unverified;
zero serve attempts, verified events and contacts. Player samples
9144; 604 complete 2+2 formations; 8684 of 9143 sample gaps >350ms.
The archive is not sufficient for autonomous acceptance, and the
reference score is incomplete. Do not promote synthetic projections,
historical labels or conditional events to independent sensor proof.
