# Player and serve diagnostic — 05 -> 06 -> 07
Fixed four 2+2 under-net virtual cameras. No actual product pixels.
Source-side candidate inference does not use reference outcomes.

YOLO 5 Hz in four new windows: 401 samples, 261 with four players 2+2,
115 with all four conditional local identities and correct team formation.
Local identities not valid across windows. Reproject boxes using joint
source calibration; merge first 120s and four windows, preserve baseline
outside them. Full replay: 219402 frames, 39012 source pairs, 27897 virtual
ray frames, 11887 stereo, 9149 selected. Player samples 9144 -> 9745,
complete 2+2 samples 604 -> 1264. One advisory pause, zero serve attempts,
verified events, confirmed points; score null. Denser measured occlusions
change virtual visibility; counts alone not accuracy.

Serve departure diagnostic: 3 source candidates within +/-1.2s of author
starts (22.42,103.64,294.34), one outside (61.72). Original evaluation
coverage count was 12 because the exact-start boundary was excluded;
corrected coverage logic in the script and gap experiments yields 14.
Virtual MHT lane: zero; direct triangulation lane one candidate at 61.72,
outside known starts. Manual sampled frames show preparation at 61.8
and serve-like swing around 64.05. No serve legality confirmed.

Far crop A/B: same 85 source frames, baseline complete formation 34,
combined 65; far-half crop helps 4,17,20, not 10, worsens 12 by one.
20 frames with >4 combined detections (not necessarily false people,
no independent box labels). Retain as research, not default.

Serve gap bracket: 1/14 known-start windows source with baseline players;
3/14 with extra far crop, plus one off-window candidate 664.74–664.84.
Brackets 63.98–64.28, 294.76–295.06, 347.88–348.14. Virtual MHT and
direct virtual lanes zero. Brackets do not establish contact, legality,
attempt number or score. Source and projected virtual geometry correlated.
Far crop is not in full replay; direct virtual lane uses previous dense
projection, not new crop occlusion estimates.

See REVIEW.md for time-coded unresolved events. Next: far-half association
with explicit false-person rejection, and multi-frame serve tracking
directly from original SWOOSH rays, not source XYZ. Independent full
match score still missing; no official score published.
