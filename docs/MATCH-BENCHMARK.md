# SWOOSH Match Benchmark

This benchmark separates prediction from evaluation. It does not expose the reference score or winner journal to the inference process.

## Prepared observations (current implementation)

From the repository root:

```sh
node benchmark/predict-match.js observations.json predictions.json v2
node benchmark/match-benchmark.js reference.json predictions.json report.json
```

Use `adaptive` instead of `v2` to compare tracker modes with identical observations and identical reference. Keep output files separate.

Observation manifest: `matchId`, `clockId`, `coordinateSystem` (`stable-team` or `physical-side-not-team`), `duration` in seconds, optional `rules` (`format`: advantage/golden, `setsToWin`), and `segments` with `id,start,end,frames,sourceDelay`. Frames have `t,frame,candidates`; candidates use canonical [width, length, height] metres, `xyz,sep,score,smooth`. No more than 8 candidates per frame. Use a single shared clock, non-overlapping intervals, and strict time order. Segment boundaries must come from observations, not reference point endings. Optional independently verified sensor evidence is passed via `verified` in the same format as `runSwoosh`. A stable-team prediction also requires an observed `nearTeam` mapping (0 or 1). Do not manufacture verified evidence from the answer key. Inference is deliberately marked incomplete until a continuous sensor pipeline certifies coverage and point boundaries.

Reference journal: same match/clock/coordinate identifiers; `complete` boolean, optional `rules`, and `points` with `t` plus either `team` (0/1) or `winnerSide` (-1/+1); optional `clipId` for diagnostics. Full score comparison requires complete stable-team reference AND complete predictions, same explicit supported scoring rules, and a finished match. The point journal score reconstruction supports advantage/golden, ordinary sets and 7-point tiebreaks; other formats are not implemented. Prediction timestamps must refer to the physical terminal event; optional `readyAt` is separate. Default matching tolerance 0.75 seconds, chronological one-to-one assignment, maximizing number of matches before minimizing absolute time error, without winner labels. Partial reference cannot establish precision, extra-point count or match accuracy. Unmatched predictions are then unlabelled, not necessarily incorrect.

The report includes correct, wrong winner, missed, unmatched, coverage, winner recall, matched winner accuracy, per-point timestamp error and diagnostic data when available. `decisionDelay` is the declared readiness minus event time, not measured hardware latency. Score equality does not substitute for point-by-point accuracy. The report lists each missed/wrong point for review; it does not automatically make manual ground truth into a sensor fixture.

## Panasonic regression

```sh
python3 tools/build.py --v2
node benchmark/run-unified.js dist/panasonic-unified.json
node benchmark/evaluate-panasonic.js dist/panasonic-unified.json benchmark/panasonic-coverage.json benchmark/panasonic-reference.partial.json dist/panasonic-match-benchmark.json
```

This replays 59 embedded archive clip entries in all three MHT modes. Six prediction journals (legacy optical vs verified FIP, each with v2/adaptive/rate-aware) are saved before the evaluator opens reference labels. Archive coverage and physical-side reference are partial. CI publishes the report and journals with the build. The legacy optical channel is not a confirmed FIP result.

## Remaining video stage

Arbitrary MP4 ingestion is not implemented. Need camera calibration, a measured image-level ball/player detector and temporal association, scene reconstruction with uncertainty, virtual sensor packet generation, and independently reviewed complete point journals. A fixed single view cannot uniquely reconstruct every 3D position. Multicamera or actual prototype recordings are preferable. Current CLI tests the prepared-observation stage, not pixels, camera realism, or the physical device. No claim of full-match readiness.

## High-rate experiment
`rate-aware` is a third selectable tracker mode, also in the archived replay. It keeps at most 32 measured samples per hypothesis (8 hypotheses, 256 retained samples maximum) so a 60 ms publication delay is representable at 240 fps; missing frames retain hypotheses for at most 120 ms since their last measurement. No invented measurements or automatic FIP witnesses. The default remains V2. See `benchmark/rate-aware-ab.js` for reproduction; no full-match accuracy claim.
