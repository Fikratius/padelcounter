# Net Blind Zone Bridge (stage 5)

The original four-camera net-centre enclosure is unchanged. The replay has a separate advisory lane for opposite-half handoffs across 120–500 ms gaps. Three distinct measured stereo fixes before and three after are required; each must use the original camera origins, available observation IDs and qualified projection. The gravity-only fit is weighted by triangulation uncertainty, checked for residuals, speed, direction and consistency between the two independent local velocity estimates. The reported clearance and crossing-time envelopes are heuristic conditional envelopes, not calibrated confidence intervals.

The bridge does not fabricate rays, certify same-ball identity, certify a net touch, infer a winner, or feed the match event timeline. A below-tape result is a model conflict/conditional prediction, not a confirmed collision. An actual collision or racket impulse can invalidate the continuous-flight assumption.

Run `node tests/net-blind-zone-bridge.test.js`. Full archived match replay uses the existing latest_mht_score CLI, now producing net-blind-zone-bridge.json and aggregate counts in report.json. The archive consists of virtual rays from uncertified original video positions, not four physical camera recordings. Independent real point-by-point score remains unavailable.

The core and streaming test file passed in a JavaScript isolate using repository triangulation, ray-flight, and observability modules. Full archive replay and native Node CI are separate checks; their results are not claimed here.
