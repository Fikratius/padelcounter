# Continuous match understanding — offline integration
Fixed four 2+2 under-net virtual cameras. 219402-frame full archived
clock, not actual product imagery. No human winners or expected score
used in detection. All outputs are advisory.

Re-track 9745 player observations (35505 detections), 3274 local
tracklets. Fixed appearance anchor 10970 assigned detections; bank
19052, but mixed conditional team samples 168 vs 2436. Agreement lane
10808 assigned, 5734 partial and 426 four-ID samples, 165 mixed team
samples. Agreement is not identity ground truth. Initial pair assignment
cannot remain fixed across the full recording; see formation epochs.

Full recording scan: source 38943 qualifying positions, 38 proposed
serves, 7 crossing/start, 25 end, 144 pause proposals. Selected virtual
MHT stereo positions 2300, no serves, 301 pause candidates. A pause is
not evidence of no play. Behavior intervals include 1457 quiet, 939
active, 1916 transitional, 643 unknown; no certified side swap.

Direct virtual ray scan: 27912 frames with rays, 11894 stereo, 11382
strong direct positions; multi-ray temporal bootstrap recovers zero
additional positions. Direct lane produces seven candidate serves, 216
pause candidates, 935 motion fragments, zero same-track rally starts.
Follow-up test downgrades six serve proposals to preparation or unresolved;
one at 00:02:57 has a possible opposite-half follow-up, with 0.84s
unobserved gap. Manual sampled frames support a red-shirt serve but
cannot certify actual virtual same-ball contact, legality or attempt.
No points verified.

New formation epoch classifier on actual Panasonic source frames:
78 widely spaced samples + 29 targeted 15s samples, 99 unique times,
60 four-color formations. Initial pairs black/white vs red/orange;
last prior formation at 00:19:45, new black/orange vs red/white
at 00:20:15, three repeated samples by 00:20:45. Manual sampled video
supports a real pair change through side access. This is not a verified
ordinary side change, and does not determine match format or reset time.
The published PADELVIC study explicitly mentions frequent calibration /
tracking breaks (doi:10.17398/2952-2218.2.89).
https://revista-padel.unex.es/index.php/padel/article/view/2406

Combined advisory journal keeps formation, activity, ball fragments,
serve candidates and unlinked boundaries in one elapsed clock;
suppresses stale initial-team labels across the uncertain session
transition. No automatic score reset or award. No real-time latency
claim; offline tracklet association uses future samples. No confirmed
last hitter, legal service, point or complete independent match score.
Prior MHT full replay remains unchanged; this iteration reruns the
complete archived observation clock and segmentation, not a fresh
full MHT pass or new complete video ball inference.

Reproduction: continuous_player_pass.py, continuous_match_understanding.py,
continuous_virtual_observations.js, continuous_virtual_understanding.py,
formation_epoch_audit.py (--window 840 1261 15 for transition),
continuous_match_report.js. Regression tests: formation-epochs,
continuous-match-report, full-match-scoring, match-intelligence and
test_continuous_match_understanding.py.
