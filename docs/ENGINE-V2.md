# SWOOSH v2 — independent engine (phase 1)
The legacy offline HTML is unchanged. This branch is a foundation, not a replacement release.
1. Capture: tools/scan-panasonic.py scans every decoded frame in the original Panasonic MP4; HSV/motion candidates are not confirmed ball detections. Needs OpenCV and local source; no download or full video execution has been completed here. CFR clock must be checked against source PTS.
2. Detection: candidate extraction only; player, racket and ball identification still require trained detectors and calibration.
3. Physics: engine/vision/tracker.js accepts calibrated rays for a stereo pair and computes a conservative scalar uncertainty proxy. The association tracker accepts triangulated candidates from any of four cameras, rejects ambiguity, and creates a new identity after gaps. No identity recovery, bounce dynamics, calibration adapter or validated uncertainty yet.
4–5. Match/referee: engine/rally/match.js consumes confirmed timestamped semantic events (not raw pixels). It handles server order, side mapping, service court, first/second serve, let, double fault, legal return, terminal event, games, sets, tie-break and tempo. Unknown endings freeze scoring. Initial player/service order is an explicit input; recognition of server, serve legality and existing optical rules are not wired to this engine yet. Set-boundary service order remains fixed in this implementation; formats allowing a new order must be configured in a later revision. Do not equate time gaps with points.
6. Score and audit: benchmark/coverage.js indexes all existing clip windows and their gaps. Partial reference contains previously manually reviewed physical-side winners, not team-labelled complete truth. No reference labels are passed to the match engine. Full-match regression is gated on complete coverage and complete independent reference; benchmark/run.js recomputes all 59 archived virtual-camera clip runs through the legacy optical referee at 25° yaw and compares decisions and readyAt against the archived baseline. This is a regression, not full-video processing or an evaluation of the new match engine.
Commands:
    node tests/engine.test.js
    node benchmark/run.js
    node benchmark/run.js --require-complete
    python3 tools/scan-panasonic.py /path/to/panasonic_final.mp4 /path/to/candidates.jsonl
    sh tools/test.sh
Next: full original acquisition and PTS validation, independent rally/serve/point labels with stable team IDs, calibrated observation adapter and event detectors, integrate existing optical rules, continuous replay and holdout evaluation.

## Replayed partial baseline
59 windows, 14,217 timestamped observation packets, one award at 37.00 s (clip 2), no changed awards or award timestamps. `--require-complete` exits nonzero while coverage or independent reference remains incomplete. The original source is not stored in GitHub; acquisition is an external prerequisite.

## Integrated HTML
Run `python3 tools/build.py --v2` then open `dist/SWOOSH-v2.html`. New panel replays all 59 archived windows, shows new ray-based tracker, per-frame uncertainty proxy and time-gated optical decisions. Real match state remains unverified (no confirmed starting roster/order/side mapping); no manual labels reach scorer. Synthetic service lab supplies only starting roster/order, uses old optical serve detector for attempts, and freezes if insufficient evidence. Existing legacy panels are preserved. No new full-video processing.

Control mode exercises artificial semantic events (fault, let, return, two points and a five-second pause) independently of optics. All five optical service controls currently abstain on serve outcome; no real Panasonic service identity is confirmed. The new tracker accepts 341 of 14,217 archived packets at its current conservative thresholds (not a calibrated recall metric). The UI regression verifies local award at 37.00 only when ready, no real match score, unresolved 03:16, and control-mode scoring/tempo. Run `node tests/v2-ui.test.js dist/SWOOSH-v2.html` after building.

## Context serve detector
`engine/vision/serve-detector.js` accepts timestamped observed pause, player position, diagonal receiver, underhand preparation and racket contact or departure signals. It emits candidate attempts only; it does not establish legality or award points. `makeOpticalReplay` accepts optional `contextSamples` and exposes candidates in the annotation journal. The current archived Panasonic packets do not supply these player signals; no actual-video accuracy improvement is claimed. Thresholds (0.7 s pause, 1.5 s gap) are provisional. Run `node tests/serve-detector.test.js`; CI includes this test.
