# Shadow Hero V0.3 — anatomy and visual fidelity gates
## Implemented
anatomy-lab.js fits a 16-joint model using ray-distance residuals, 17 fixed target segment/width lengths (soft penalties), a previous-frame prior, a weak depth anchor, and optional explicitly declared grounded-ankle constraint. Generic adult proportions are configurable by a global subject scale, not estimated from truth. No joint angle limits, axial twist, mesh, per-subject limb calibration, learned motion prior or multi-hypothesis temporal smoothing yet. Missing points may carry forward from the last frame; this is marked temporal-only, never measured. Long frame gaps >120ms reset the reference evaluator; longer per-joint occlusion age still needs tracking. All reconstructed joints are metricValidated:false, coaching disabled.
 
## Results (same synthetic benchmark, not holdout)
12 scenarios, 4,320 frame evaluations, 69,120 joint samples. 1px independent noise, dropout 0/15%, grounded ankles explicitly assumed. At 10m/no dropout raw MPJPE 1.877m, anatomical 0.397m; root-relative 0.114m. At 2m raw 0.065m (33% support), anatomical 0.144m (100% support); not directly comparable because support differs. Elbow MAE still 27.6–60.8 degrees without dropout; planar baseline performs better on elbow angle. Segment target residuals ~2–3mm are NOT independent measurement accuracy. Low reprojection residual does not resolve depth ambiguity. Do not select this method for coaching yet.
 
## Run
```sh
node test-anatomy.js
node anatomy-lab.js > anatomy-report.json
node evaluate-anatomy.js independent-reference.json
```
Input schema as BENCHMARK.md; optional sample.grounded true only for confirmed stance, optional subjectScale map of player ID to independent scale. Evaluator separates references and observations, reports common stereo support, and outputs coachingAllowed:false. Tests executed using committed sources in JS module harness; native Node/browser not run. Real footage unavailable: original Dropbox hostname could not resolve in current execution environment. No claim of real match validation.
 
## Scientific fidelity acceptance — proposed R&D targets, not achieved
- Held-out real movements: volley, bandeja, smash, defensive turn, jump, player overlap; independently calibrated reference or mocap; split by athlete and recording.
- Report absolute and pelvis-relative MPJPE, per-joint angular MAE, p90, coverage, observed/inferred split, temporal jitter, foot sliding, failure rates. Separate same-support comparison from total coverage.
- Initial targets: pelvis-relative MPJPE <=5cm; major joint angle MAE <=10deg for tips, p90 <=20deg; only provide a tip when uncertainty and context support it. These are engineering targets requiring validation, not universal coaching standards.
- Next: calibrated per-subject skeleton, articulated joint rotations and limits, alternate elbow/knee depth hypotheses, confidence-aware temporal smoothing, foot contact states, occlusion age, real image detector. Benchmark prior-only vs data-driven and hold out athletes.
 
## Visual fidelity acceptance — separate workstream
- Identity assets must be consented: player photo/short phone capture and stable body parameters; professional likeness licensed. Without identity assets use clearly labeled generic avatar; never claim it resembles actual athlete.
- Rigged mesh (glTF or equivalent), fixed anthropometry, skin/clothing/hair materials, stable facial identity, deformation and joint orientation; retarget with foot and hand IK, no limb stretch or foot skating.
- Three modes: original video + translucent hero, two recognizable bodies side by side, 360 view with inferred movement explicitly labeled. Keep actual hero identity and user-proportion Future You distinct.
- Separate quality measures: blinded recognition by participant/authorized reviewers; silhouette and held-out view alignment; motion naturalness, temporal jitter, skinning artifacts, foot sliding, racket-hand continuity; usability test whether users understand differences without reading numeric metrics.
- Never generate missing biomechanics to make avatar prettier. Display measured/inferred status; suppress unsupported numerical claims. No avatar rendering or identity matching implemented in V0.3.
 
Hardware unchanged; referee path untouched.
