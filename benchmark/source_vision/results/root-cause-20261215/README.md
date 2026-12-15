# Root cause investigation — 2026-12-15

Goal: first independently verifiable real game, not a higher guessed score.
Fixed device geometry: one-sided 2+2 under-tape housing. Panasonic/GoPro are
external source cameras, not recordings from the actual SWOOSH device.

## Four-lane full-archive ablation (219,402 frames)

The same source archive (39,566 positions, 38,977 available by t+350ms)
feeds direct component replay, without MHT/graph. No reference outcome
enters inference.

| Lane | Accepted stereo | Exchange candidates | Score estimates |
|---|---:|---:|---:|
| Nominal | 13505 | 40 | 0 |
| No player/size gate (FOV+mesh retained) | 13818 | 40 | 0 |
| Exact rays, same baseline, no visibility restriction | 24666 | 115 | 0 |
| Source-coordinate diagnostic control | 38977 | 140 | 0 |

The last control uses fictitious 3m baseline and tiny angular sigma, not
a hardware recommendation. Source 3D hypotheses remain fallible. Nominal
rejections: 464 depth uncertainty, 91 angle; exact bearing rejections:
13037 angle, 1274 depth uncertainty. Source intervals >500ms: 1143.
Thus removing simulated optical loss does NOT close the game. Existing
source continuity, last-hitter / state and physical contact models also
block score. See bottleneck.json.

## Availability and source recovery

Late-source metadata nominated 589 frames in 55 clusters. The old
position/pixels were not used for reselection. Bounded actual-pixel beam
and two held-out local flight fits replaced 99 positions (no new frames).
This is a retrospective stored-clock availability test, NOT measured
350ms CPU latency. Remaining late source positions: 490. At #10, 15/34
late recovered; #20, 0/46 in terminal window. At #12, 0/16. Original
full integrated replay after replacement: 219402 frames, 39566 source,
31602 ray frames, 388 excluded ray-bearing frames, 10456 selected
(previous 10426), 40 starts, 40 unresolved, 0 estimates. The replay
ran before the new rejection counters were added. No reference outcome
supplied. See deadline.json and live-deadline.json.

## 2D and native source-ray controls

Apache external heuristic, same original data first 1052.22s:
32851 selected monocular positions yielded 101 conditional awards and
2/8 time+side matches; 9873 same pixels restricted to frames in stereo
archive yielded 36 awards and 3/8; actual stereo-pair source pixels
9976 positions, 37 awards and 3/8. No full reference; one historical
label disputed. Do not equate these matches with precision or game
accuracy. The external comparator is not an autonomous verified referee.

Original asynchronous pixel survey: 296 deduplicated nominations,
247 fit attempts, 22 nominal fit candidates, 14 unstable, 8 stable
conditional net contacts; #52 contact at 1020.863s, holdout 1.381 px.
Hypotheses not admitted to the score. Different radii and held-out
phases test robustness but are not independent identity or calibration.
Net+floor versus net-only and unrestricted kink: zero accepted terminal
floor fits among eight candidates (7 unresolved, 1 insufficient suffix).
Reachability on original-camera model states: #52 has unavoidable
own-side floor under moderate chosen assumptions, not under conservative
assumptions. Only 4232.057s passes conservative envelope; no recent
exchange in that source-coordinate control. This is not a certified
point. See native-net-final.json, native-net-floor.json and reachability
files. No new GoPro decode.

## Engine fixes

Opt-in userGameStartRequired prevents warmup from contaminating score
state. Explicit user_game_setup START sets initial score and side map;
new method accepts explicit side map after side change. First server
side is metadata, not yet proof that the first observed stroke is a serve
or that service order is correct. User setup does not certify anything
in the ordinary/verified lane. Synthetic first game + next point after
side change passed. New terminal-reachability module only produces a
conditional physical result; not connected to scoring authority.
Automatic score report records explicit rejection conditions and fit
diagnostics, including a double bounce outside an active exchange.

14 focused JS regression files passed: user-game-start,
automatic-score-flow, double-bounce-score, ordinary-journal,
live-runtime, live-ordinary-flow, net-score-recovery, mixed-bounce-fit,
mono-net-drop, net-motion-proposal, rally-segmentation,
full-match-scoring, terminal-reachability, net-ending-fit.

## Reproduce

From repository root, with the local source archives and calibration:
- score_bottleneck_ab.js ARCHIVE PLAYERS OUT [comma-separated lanes]
- deadline_pair_recovery.py ARCHIVE CAL RAW_A RAW_B REF OUT_ARCHIVE REPORT
- full_causal_gap_recovery.py ARCHIVE CAL RAW_A RAW_B REF OUT_ARCHIVE REPORT
- native_ray_net_survey.py / native_net_floor.py / native_net_reachability.py
  (see --help for exact argument order)
- net_reachability_audit.js STATES BOTTLENECK OUT
- live_runtime_replay.js ARCHIVE PLAYERS OUT optimistic mixed

No full independent reference score is available yet. No real-game
accuracy or physical-device performance certification claimed.

## Diagnostic rerun and full-archive gap recovery

The 350ms direct component rerun after replacing the 99 late positions
returned 13,543 nominal accepted stereo positions (+38). At #10, the
number of usable ray-bearing frames in the terminal window went from
0 to 13, including 7 accepted stereo positions. #20 remained empty.
No accepted net/floor outcome. The nominal scan recorded 2841
arc_support and 1880 no_supported_net_drop rejections, not unique
points. In the source-coordinate control, two double-bounce candidates:
492.24s no_active_exchange; 793.20s receiving_side_matches failed
(last departure side -1, first bounce side -1). Neither is evidence
of a true point. The score-flow diagnostics do not relax any gate.

Full-archive causal gap search (no recursive recovery anchors):
179836 empty frames, 13602 locally anchored, 6462 stable held-out
flight models, 1075 agreeing raw-pixel selections, 643 accepted
model-assisted two-source-ray additions. None fell in the eight
historical terminal windows. Input source count now 40209.

Original Panasonic AAC audio, eight two-second clips: no peaks at the
chosen robust spectral-flux threshold, in candidate or 48 neighboring
control windows. Not proof of absence of impact; clock/microphone
position uncalibrated. No acoustic evidence admitted to scoring.

## Delayed playout control

Same original archive and nominal optics, direct components only:
350ms / 1s / 2s give 38977 / 39145 / 39342 available source positions,
13505 / 13582 / 13639 accepted stereo positions, and 40 / 40 / 41
exchange candidates. Zero point estimates in all cases. At #20, 2s
allows 40 of 46 source positions into replay; 24 frames have rays,
but none yields accepted stereo. Waiting alone does not solve scoring.

## Final integrated replay

    {
      "frames": 219402,
      "source": 40209,
      "rayFrames": 32148,
      "deadlineExcluded": 388,
      "selected": 10667,
      "automatic": {
        "frames": 219402,
        "exchangeStarts": 40,
        "scans": 230,
        "netFits": 0,
        "monoFits": 0,
        "monoEstimates": 0,
        "doubleBounceEstimates": 0,
        "doubleBounceRejected": 0,
        "monoContinuationFrames": 18,
        "floorMissing": 0,
        "contradictions": 0,
        "estimates": 0,
        "reviews": 40
      },
      "diagnostics": {
        "net": {
          "arc_support": 2773,
          "no_supported_net_drop": 2012
        },
        "mono": {
          "insufficient_arcs": 189,
          "fit": 124
        },
        "doubleBounce": {},
        "doubleBounceCases": []
      },
      "verifiedPoints": 0,
      "officialScore": null,
      "elapsedSeconds": 332.51822005899993
    }

No verified start or team mapping supplied; no reference winner entered inference.
