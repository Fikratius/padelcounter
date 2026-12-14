# Continuous Match History — V1

Original net-centre 2+2 camera geometry and rule engine remain unchanged. The full replay now maintains one recording-wide frame index independent of compute windows. Every archived frame is stored, including frames with no source position, no virtual ray, or no MHT processing. The journal stores capture and availability clocks, camera and observation IDs, tracking status, window ID, selected observation IDs and delayed revisions. No gap is interpreted as a point or pause.

Outputs:
- match-history-frames.jsonl.gz: per-frame evidence index in acquisition order.
- match-history.json: complete frame-count check, blind intervals (including trailing gap), compute windows and late revisions.
- event-timeline.json: existing candidate/verified event stream. No diagnostic observation becomes a verified event.
- report.json: recording coverage counts, distinct from ball coverage and scoring confidence.

The verified-input match replay additionally exposes lastKnownState, openRally (serve identity, ball ID and collected contact history), before/after state in the adjudication audit, and scoreBefore/scoreAfter for each awarded point. A coverage gap leaves the confirmed prefix unchanged and preserves open rally context. All states can be reconstructed by replaying the complete event journal; late data do not rewrite earlier measurements. This is not yet a streaming hypothesis manager: the raw replay's compute windows still restart MHT, and contact identity/deduplication, cross-window physical hypotheses, independent serve and ball verification, and automatic scoring remain open.

Test: node tests/match-history.test.js; node tests/match-intelligence.test.js. Both committed tests passed in a JS isolate with the repository's real scoring modules. Full archive replay/native Node CI has not yet been verified.
