# SWOOSH v2 — independent engine (phase 1)
The legacy offline HTML is unchanged. This branch is a foundation, not a replacement release.
1. Capture: tools/scan-panasonic.py scans every decoded frame in the original Panasonic MP4; HSV/motion candidates are not confirmed ball detections. Needs OpenCV and local source; no download or full video execution has been completed here. CFR clock must be checked against source PTS.
2. Detection: candidate extraction only; player, racket and ball identification still require trained detectors and calibration.
3. Physics: engine/vision/tracker.js accepts calibrated rays for a stereo pair and computes a conservative scalar uncertainty proxy. The association tracker accepts triangulated candidates from any of four cameras, rejects ambiguity, and creates a new identity after gaps. No identity recovery, bounce dynamics, calibration adapter or validated uncertainty yet.
4–5. Match/referee: engine/rally/match.js consumes confirmed timestamped semantic events (not raw pixels). It handles server order, side mapping, service court, first/second serve, let, double fault, legal return, terminal event, games, sets, tie-break and tempo. Unknown endings freeze scoring. Initial player/service order is an explicit input; recognition of server, serve legality and existing optical rules are not wired to this engine yet. Set-boundary service order remains fixed in this implementation; formats allowing a new order must be configured in a later revision. Do not equate time gaps with points.
6. Score and audit: benchmark/coverage.js indexes all existing clip windows and their gaps. Partial reference contains previously manually reviewed physical-side winners, not team-labelled complete truth. No reference labels are passed to the match engine. Full-match regression is gated on complete coverage and complete independent reference; benchmark/run.js currently reports the archived baseline, not a new optical run.
Commands:
    node tests/engine.test.js
    node benchmark/run.js
    node benchmark/run.js --require-complete
    python3 tools/scan-panasonic.py /path/to/panasonic_final.mp4 /path/to/candidates.jsonl
    sh tools/test.sh
Next: full original acquisition and PTS validation, independent rally/serve/point labels with stable team IDs, calibrated observation adapter and event detectors, integrate existing optical rules, continuous replay and holdout evaluation.
