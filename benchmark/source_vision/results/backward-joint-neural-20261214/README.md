# Joint Neural Stereo V1 — backward stage 02
2026-12-14. Source-view diagnostic, unchanged SWOOSH 2+2 under-net geometry.

Fixed bank: 12 learned-score leaders and 4 raw-rank reserves. Neural logit
clipped to +/-2, averaged over original measured track observations.
Epipolar shortlist uses geometry and bounded appearance prior, keeps
geometry reserve. Existing asynchronous joint physical fit stays unchanged.
Path assembly counts each measured frame once; near-equal competing paths
abstain. No cross-view descriptor comparison or calibrated probabilities.
This is joint track-hypothesis ranking, not yet a full per-frame joint MHT.

| Historical marks | Geometry64 correct/wrong/missing | Neural64 correct/wrong/missing |
|---|---|---|
| 10,20 (62) | 0/10/52 | 27/6/29 |
| Other five windows (139) | 33/31/75 | 63/20/56 |
| Total (201) | 33/41/127 | 90/26/85 |

Development samples, not independent test data. No label coordinates or
winner in inference. The five further windows are defined by historical
mark timestamps, not an independently sampled evaluation. The original
appearance model uses historical folds; no training was performed here.
Neural64 is retained as an experiment; errors remain, notably point 17.
Full replay inserts only 94 formerly absent measured pairs in the two
target windows; offline readiness includes the window-level search delay.
No changes to baseline thresholds, geometry or scorer certification.

## Full diagnostic replay
219402 frames; source pairs 38943 -> 39037, virtual ray frames
27886 -> 27952, stereo 11883 -> 11902, selected 9158 -> 9159.
Merged source marks: 62 correct / 0 wrong / 139 missing ->
89 correct / 6 wrong / 106 missing. No official score or verified contacts.
Of 94 inserted positions: 28 no virtual observations, 47 monocular,
19 stereo; all stereo observations belong to window 10. Window 20 has
no stereo seeds. 92 positions have >500 ms offline availability delay.
Final frame journal reports 10 selected new frames, whereas full report
counts provisional selected rows net +1. These counters have different
semantics (revisions and different evaluation time windows); do not
equate them with independently correct positions. Full replay takes
about 101s including export and evaluation.

Keep previous refusion as baseline. Next: joint candidate retention with
bounded fixed-lag readiness and monocular recovery from preceding stereo,
without publishing model-assisted points as independent measurements.
Point 17 requires investigation of candidate formation. All seven windows
remain historical development tests; no complete independent score log.
