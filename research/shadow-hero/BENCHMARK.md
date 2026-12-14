# Shadow Hero — human optics R&D V0.2
Independent from the referee; nominal central 2+2 layout based on docs/ARCHITECTURE.md and real14/layout.js. Court axes: x longitudinal ±10m, y lateral ±5m, z up. The nominal camera origin x=0 is an explicit simplification; 1280×800 rectilinear approximation, no lens distortion. Same half only, yaw ±25°, baseline 0.12m, optical height 0.76m, 110°×90°.
 
## Reproduce
From this directory:
```sh
node test.js
node test-benchmark.js
node human-benchmark.js > human-benchmark-report.json
node body-depth-lab.js > body-depth-report.json
node evaluate-reference.js /path/to/independent-reference.json
```

48 synthetic scenarios, 17,280 frame evaluations, 276,480 joint samples. Each scenario is 60 synthetic frames × 2 halves × 3 lateral positions (−3,0,+3m); longitudinal distances 2,3,5,7,9,10m; Gaussian noise sigma 0,.5,1,2px; independent observation dropout 0 or .15. Oracle joint correspondence; no detector, self-occlusion, motion blur, net, hardware sync or calibration error. Counts are repeated synthetic evaluations, not unique real frames. Report errors only together with coverage.

At 1px/no dropout raw stereo MPJPE (m): 0.065,0.149,0.469,0.971,1.519,1.877. At 2/3m paired coverage is 33%, 5m ~50%, 7–10m 100% in this limited position set. Raw per-joint depth is unstable. Shared stereo median and grounded-ankle depth plane are diagnostic alternatives only. Ground plane at assumed ankle height 0.10m gives MPJPE 0.157–0.399m at those six distances; changing the assumption to 0.15m degrades the far result to ~1.13m. Synthetic feet are stationary at 0.07m. Both alternatives flatten the body into a plane and must never be treated as validated articulated 3D or used for coaching. Inferred points have metricDepth:false.

## Independent-reference input
```json
{"schema":"shadow-evaluation/0.1","captureMode":"virtual-image","matchId":"...","clockId":"...","calibrationId":"...","referenceIndependent":true,"samples":[{"t":0,"playerId":"p1","reference":{"head":[5,0,1.7]},"observations":{"head":[{"id":"1:-1","u":500,"v":300},{"id":"1:1","u":700,"v":300}]}}]}
```
Example values illustrate format only, not a valid measured match. Reference: independent mocap or calibrated external reference in court meters; observations: measured 2D joints in SWOOSH pixels from physical cameras or rendered virtual images, not projected truth keypoints. Missing joints may be omitted. Calibration must currently match the nominal camera model; physical lens parameters and per-camera distortion remain unimplemented. Source provenance is declarative, not independently authenticated. No measured real-match benchmark yet: repository docs/DATA.md link Panasonic/GoPro media but the media are not available in the checkout, and access failed in current runtime. Do not mix their clocks without synchronization. Original external recordings are not actual SWOOSH camera images.

## Next
Obtain originals, calibrate both external views and align clocks independently; identify four players and annotate validation frames. Run a separately licensed 2D pose estimator on real images, keep per-joint confidence and track IDs; test across distance, overlap, stroke and visibility. Implement a full articulated model with fixed subject segment lengths, joint-angle limits, temporal priors and contact-aware floor constraints, with leave-out validation. Separate measured, inferred and unobservable data; publish angular errors and coverage for each. Only then drive a rigged, anatomically natural human mesh and optional consented identity assets. Render quality cannot substitute for measured motion accuracy.
