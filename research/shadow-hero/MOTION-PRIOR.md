# Shadow Hero V0.4 — Human Motion Prior
## Scope
Experimental heuristic (not a trained model). No camera or referee changes. V0.3 supplies torso and initial joints. Each limb gets a lattice of mid/end depth candidates along observed rays plus baseline candidates; score uses reprojection, soft generic segment lengths, broad included-angle range, weak depth penalty and declared grounded ankle constraint. Retain up to 12 diverse states per limb. Dynamic programming selects a sequence from all available frames using first-order relative motion continuity. Forward/backward path costs provide near-optimal angle spread; this is a heuristic ambiguity indicator, NOT calibrated confidence. Do not equate smooth output with measured truth. No limb twist, joint-specific flexion axis, learned model, full-body coupled hypotheses or mesh yet.
 
## Run
```sh
node test-motion-prior.js
node motion-prior.js > motion-prior-report.json
```
Input to reconstruct(rows, options): one player, increasing timestamps in seconds, observation packet as human-benchmark.js; optional grounded explicitly true, optional options.scale and ankleM. Gap >120ms resets temporal state; joints not observed >120ms are removed. A missing entire frame currently yields unavailable rather than purely predictive output. Independent player tracks must be supplied separately. No coaching enabled; all estimates metricValidated:false.
 
## Development results
12 scenarios, 4320 frame evaluations, 69120 joint reference samples; same synthetic benchmark as V0.3, same seeds/noise/dropout, not held-out. Comparison on common reconstructed joints and common angle samples. At 3m, no dropout, right elbow MAE 56.0 -> 12.6 deg, but at 15% dropout 57.0 -> 50.7 deg. At 5–10m no consistent angular improvement. Right wrist position improves at 2m (26.7 -> 11.7cm) but can worsen at other distances. Near-optimal angle spread frequently >20deg (~69–86% of limb frames by scenario); not a calibrated coverage interval. Overall accuracy insufficient for coaching, do not replace V0.3 or planar baseline globally. No real video available in this checkout; no claims of real player validation or visual likeness.
 
## Next decision
Use actual image-based 2D detections and independent motion capture on held-out subjects; estimate per-subject limb lengths, full body orientation and foot states; compare a licensed learned 3D temporal pose prior with this geometric baseline under 2+2 optics. Measure common-support absolute/root-relative errors, angles, coverage, occlusion recovery and calibration of uncertainty. Realistic digital human remains separate: rigged identity-specific mesh, body calibration, skinning, foot/hand IK and visual acceptance as ANATOMY.md. A photorealistic avatar is not evidence of correct motion.
