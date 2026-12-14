# Source vision pilot

This branch is based on rate-aware-validation; source camera observations are kept separate from SWOOSH optical packets. No reference winners enter the inference pipeline.

- pixels.py: decode sequential frames, preserve clock/proposal cap, classical dual-sided motion/color/contrast candidate proposals. No trained detector yet.
- stereo.py: reconstruct rays using archived Panasonic/GoPro calibration and explicit clock offset; retain alternatives using geometry and two-sided local ballistic support. Motion support is not proof of ball identity. Source video clock offset remains uncertified.
- replay.js: pass candidate stream to all three MHT trackers, preserve pixel provenance, expose unconfirmed contacts and FIP review. Compare to image anchors only after predictions.
- team.js: appearance association prototype using four observed player descriptors and initial physical halves. Does not detect players; ambiguous/missing detections do not change the team map or award points.
- source-media workflow: bounded 45-second media acquisition pilot; video never uploaded in artifacts.
- source-vision workflow: replay four archived high-rate candidate windows; compare the old stereo and new candidate-retention modes. This is development data, not a held-out test.

Commands from repository root:
    python benchmark/source_vision/pixels.py Panasonic.mp4 GoPro.mp4 pixels.json
    python benchmark/source_vision/stereo.py video pixels.json source.json --offset 0
    node benchmark/source_vision/replay.js source.json replay.json
    python benchmark/source_vision/stereo.py archive archive.json
    node benchmark/source_vision/replay.js archive.json archive-replay.json

The video path is offline and retains candidates in memory. Full match performance, calibration, camera alignment, virtual four-camera projection, validated contacts, player detector and independent complete score journal remain unverified. Do not treat source MHT contact proposals or synthetic team tests as automatic point awards.

The second stage adds bounded 500-frame stereo ranking blocks (three-frame context overlap), source surface evidence with geometric/time/provenance checks, virtual 2+2 projection using historical player positions and the old 25 Hz candidate-array replay. Surface evidence and virtual projection remain advisory. Historical empty frames may be unprocessed; this is not full original-video coverage.

Full-run workflow: `full-source-match.yml` acquires each original separately (bounded download, no raw media upload), streams compressed frame/ball and low-rate HOG player proposal journals, estimates an advisory audio clock offset, reconstructs the full source timeline in overlapping blocks, and carries source and virtual MHT states across the entire timeline. It does not claim FIP point verification or an independent full reference. The full run is a research-only processing attempt, with 240-minute per-camera and 45-minute reconstruction limits. Review GitHub Actions logs before making any coverage/accuracy claim.

The full-stream smoke test uses synthetic two-camera MP4 files and synthetic player observations; it checks frame conservation, chunk overlap, audio-offset sign and no fabricated FIP points. A separate audit reads the real 45-second media artifact only after predictions exist and compares the previously reviewed 00:36.9 point.

Pin OpenCV 4.12 and NumPy 2.2 for the HOG API. A person detector initialization/runtime error is reported explicitly in the manifest and cannot terminate the ball journal. The corrected full-run workflow stops the specific superseded attempt 49179278819 before starting replacement jobs; future runs share a cancellation group.

## Independent reference and source A/B

The PadelVic author workbook provides 54 play intervals ending at Panasonic frame 52611 (1052.22 s at 50 FPS), with no winners or score. The workbook duration field implies 30 FPS, so timing must be checked against original media. `reference_inventory.json` records eight historical winners and 46 unresolved outcomes; four of those unresolved endings were visually examined in both camera sheets, without certifying a winner. Early observed shirts: black+white versus red+orange. No complete stable team mapping. Source motion A/B on 201 prior anchors: 89/201 candidate availability with historical offsets for both variants; selected correct 15 vs 14, wrong 14 vs 11. No promotion to main. Actual 45-second pilot: 352 vs 393 published positions, 61 vs 41 contact hypotheses, 0 verified points. `motion-ab-results.json` records the measured result. External Padex TrackNet is a research-only independent benchmark, not an integrated dependency; inspect its run results and licenses before any adoption.

## Source recovery, visual clock and external neural test

Measured on 201 prior development anchors: baseline MHT 15 correct / 14 wrong / 172 missing; offline 240 ms local fit tight 41/17/143, moderate 58/31/112, robust 50/19/132. These are selected measured candidates, not interpolated observations, and not a causal live-latency result. Multiple local paths can still select different objects between consecutive windows. The actual 45 s pilot includes candidate positions near the net after 37.02 s, but the prior reviewed net contact at 36.9 s remains unconfirmed. Visual clock scan: candidate availability 64/201 with zero offset, 89/201 with prior offsets, 82/201 with unconstrained visual maxima, 73/201 with the confidence gate (4 of 7 windows accepted). Not independently calibrated. External Padex TrackNet (pinned weights hash in report) on 99 original Panasonic marked frames: 7 correct, 1 wrong, 91 missing; classical top-one 50 correct, 49 wrong; classical candidate oracle 98/99. Do not adopt this checkpoint. The two-camera original raw-window audit is a separate job; full source run continues on its pinned commit, unaffected by new research commits. No complete point ledger or score equivalence yet. See `source-recovery-results.json` for actual run results.

## Measured continuity and source stereo bottleneck

Real original two-camera raw audit (run 49181746509): 201 existing visible marks, cap 96 retains 98/99 Panasonic and 98/102 GoPro marks; at historical offsets all geometric pairs contain 134/201 per-view anchor matches, but the old top-eight rank contains 6/201, and independent local flight fit selects 0 correct. At cap 48, 192/201 raw per-view marks, all geometric pairs 121/201, top eight 31/201, fit correct 4/201. A per-view match is not a verified pair or ball identity. Enlarging the raw cap without changing stereo rank worsens selection.

New offline path graph (run 49182049311): preserves measured candidate provenance, multiple local flight hypotheses, bounded paths (max 3 s), explicit tracklet IDs and ambiguity suppression. Strict archive result 59 correct / 16 wrong / 126 missing across 201 historical marks, 19 tracklets; robust 59/21/121. On actual 45 s pilot strict produces 1272 observations in 88 tracklets, longest 51 observations / 1.28 s, six ambiguous segments suppressed. Two geometrically supported wall/fence hypotheses, neither confirmed; no net contact near known 36.9 s. Physical contacts require two fitted measured arcs, same tracklet, distinct observations and conservative geometry. Synthetic gap, competing tracks, net/floor/fly-through tests passed. A provisional inter-tracklet bridge has its own regression; it cannot certify identity or score. Wider 2D-support and diverse stereo ranking experiment runs on original pixel journals (no winner inputs). Full original processing is still on the pinned prior commit; these offline methods have not been integrated into the full-match run or main. See `continuity-results.json` for evidence. No confirmed FIP score.
