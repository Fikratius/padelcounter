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
