# External engines comparison — 2026-12-15

Research only, third-party code remains in a separate workspace.
No production SWOOSH changes or external source redistribution.

Pinned clones:
- jpliem/padel_analyzer ea9500febc5cbad190af5375e097eac74d460d3e — no license file found; obtain permission before reuse.
- rondo-labs/Padex d1b95137ea559ea0150939faf7232a9eb884d590 — GPL-3.0; assess compliance before integrating into commercial software.
- Vlad-168/PadelAnalyzer 5c3548d4403fc8e31192b0f983c808b2f0b9c92b — Apache-2.0; retain required notices if incorporating code.

Native selected upstream tests: 64/64 Padel Analyzer (rules, scoring,
state, bridge, point-end); 69/69 Padex (bounce, shot, point segmentation,
shot classification). Not independent validation of physical recognition.
Separate environment with existing OpenCV/Torch reused, pytest, pydantic,
filterpy, openpyxl added. No whole external GUI or heavy neural model
pipeline deployed; Padex event modules imported independently of UI,
Vlad computational definitions loaded unchanged without GUI.

## Shared source positions

All methods receive the previous PADELVIC recovered source stream
(39566 candidates, 39324 within x/y/z bounds), not physical SWOOSH video.
Conditional player assignments use latest existing player sample
(max 650ms age), not confirmed identities. Padel Analyzer legacy
EventDetector and PadelScoringEngine process full source stream, with
near/far first-server assumptions and fixed physical-side attribution.
Padex default event components and Vlad pixel-space event detector
process first 1052.22s (9903 usable source positions). Vlad receives
actual archived Panasonic selected pixels; player centers projected
from source court positions, not independently tracked by Vlad.
Padex confidence=1 is an adapter placeholder for supplied positions,
not an estimate of detector accuracy. No reference loaded for inference.

At 1052.22s:
- Padel Analyzer near initial server: 31 awards (30 double faults,
  1 double bounce); 1/8 historical time+side coincidences (+/-1s).
  Far initial server: 28 awards (27 double faults, 1 double bounce);
  1/8. Full clock near 123 awards / sets 1-1, far 125 / sets 0-2.
  These are unverified and sensitive to initial assumption.
- Padex: 110 bounce proposals, 274 shot proposals, 63 pause boundaries,
  55 inferred winners. 6/8 nearest last-shot timestamps within 1s;
  1/8 same side. Last shot of each segment automatically assigned winner,
  so this is not a rules referee. Four mismatches on undisputed historical
  labels plus one disputed label.
- Vlad: 53 events, 36 with conditional side attribution (13 net,
  14 out, 9 winner), 17 unresolved side. 3/8 time and side coincidences,
  all net (#12 196.02s, #20 357.24s, #52 1021.78s). Error events have
  empty team field upstream; adapter uses current known side of attributed
  player only when available. Not certified points.
Historical 8 labels are incomplete; #22 disputed. Matches by nearest
timestamp are not proof of correct mechanism (e.g. analyzer's coincidence
is a double fault, not the historically described rally ending). Full
match precision/recall and actual score cannot be determined.

## Original video test

Fresh decode of four nominated 7s clips of Panasonic (1400 frames,
50fps, resized 1500x810 calibration coordinates). Default classical
Vlad BallDetector and Padel Analyzer FastBallDetector, no neural
fallback. Vlad event detector gets existing player context.
Three historical development windows provide 65 marked Panasonic pixels;
within 15px: Vlad 33 correct,32 wrong,0 missing; analyzer fast 13
correct,48 wrong,4 missing. All frames with returned blob are not
necessarily actual ball detections. Vlad produced one time+side match
(#12 at 196.68s), no match #2/#20/#52. Other events not automatically
false without complete independent annotations. No new GoPro decoding,
no actual SWOOSH camera images.

## Restricted SWOOSH observation control

Older mac-global-rally-replay frame journal, select only exact unique
matching trackId + selected observation IDs + in-court positions:
2829 hypotheses, 718 within first 1052.22s. NOT all selected MHT frames
or current V5 output. Vlad uses projection of estimated xyz into
Panasonic image plane, not actual observed pixels. Padel Analyzer
near/far 29/30 unverified awards across clock, Padex 41 candidates and
Vlad 2 in first labelled portion. All 0/8 historical time+side matches.
Not a matched hardware benchmark; confirms no improvement shown on
this restricted input.

## Semantic probes

Six supplied-event probes of external PadelRulesEngine in rule-probes.json.
Standard net drop, direct opponent glass, legal floor/glass return,
two faults work. A second bounce on the original hitter half after a
legal bounce returns review, while FIP permits awarding last hitter.
Net serve + correct box + glass + fence: inspect intermediate outputs,
the implementation can emit let before observing subsequent fence.
Do not replace SWOOSH's existing formal rule engine wholesale.

## Recommendation

Vlad net-ending motion logic is a useful independent candidate lane:
use direction toward net, observed deceleration, last-hit candidate and
opposite-half evidence to nominate terminal windows. It must not be a
direct scoreboard authority. Validate negative cases and actual four
camera observations before using it. Padex segmentation as search
prior only, never last-shot winner rule. Keep FIP grammar, uncertainty
branches and journal. No real full game has been counted.

## Reproduce

From separately cloned workspace under padeltracker-experiment/external-engines,
set SWOOSH_EXTERNAL_WORKSPACE to its absolute path and use a Python 3.12
environment with OpenCV, NumPy, Torch and Pydantic. Inputs are existing
local source archive, player consensus, calibration, MHT journal and
Panasonic file. Scripts accept SWOOSH_MHT_CONTROL=1 for restricted
control. Use pinned revisions above. External code and videos are
not bundled. Results are saved in external workspace results/.
