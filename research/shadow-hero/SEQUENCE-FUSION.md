# Shadow Hero V0.6 — P0 integration and priority tracker

Hardware/referee unchanged. Research prototype, not a released feature.

## Completed experimental work
- Robust offline pelvis depth: median pairwise slope and median intercept over a local ±0.5s window of triangulated pelvis samples. Needs current pelvis pixel(s), at least three admissible nearby stereo samples and stereo within 120ms. Does not estimate continuous unseen pelvis; no causal claim.
- Neural local depth and personal length targets enter V0.3 as soft residuals. Multi-view ray features, up to one missing window sample per joint, only relative model prior, independent subject scale/segment lengths; generic widths fallback. Unseen joints expire after 120ms. No full rotations or automatic anthropometry. Learned prior can be disabled. All outputs metricValidated:false, coachingAllowed:false.
- CMU development benchmark: 9632 frame evaluations, 9515 accepted frames, 9135 with learned prior, 16 scenarios. Actual recorded local movements, injected root translation, synthetic 2+2 keypoints with 1px independent noise and 0/15% independent dropout. Same IDs as V0.5; not fresh holdout. At 9m/no dropout common-support pelvis error 1.408m -> .503m; at 15% dropout 1.438m -> .581m. V0.3 comparison is intentionally weak with no grounded assumption and generic anatomy; do not attribute all gain to the neural prior.
- Fresh-recording-ID ablation: CMU 013/13_10 and 016/16_41, 1680 frame evaluations, 6 scenarios. No parameter tuning on these results. Same root filter for generic lengths / personal lengths / personal+neural. Local error falls in all six rows; absolute error worsens in one of the two recordings at 7 and 9m compared with personal-only. At 9m full model absolute error remains .694m and 1.150m respectively. Source IDs may overlap human identity; not actual padel, camera frames or true court trajectories. Results conditional on common support, no uncertainty calibration.

## P0: PadelVic
Official source https://github.com/UPC-ViRVIG/PadelVic ; Xsens 60fps, one player, all games, 183MB as listed by authors. Archive link: https://www.dropbox.com/scl/fi/sl5hdlr6bal69v2acdbei/bvh.zip?rlkey=13ttllqg65ayoujhozpy75yzd&dl=1 . Download attempt failed DNS resolution in runtime; archive not obtained. Research-only per upstream README. No training on these data and no commercial permission implied.
New local intake: node padelvic-intake.js input.bvh (inspect joint names and frame rate). Then node padelvic-intake.js input.bvh verified-config.json. Explicit mapping for 16 joints, verified metresPerNativeUnit, source axes x-right,y-up,z-forward, researchOnly:true, optional stride/firstFrame. It rejects unsupported axes rather than guessing; transform other axes before ingestion. Config example: {"researchOnly":true,"jointMap":{"pelvis":"<actual name>", "...":"..."},"metresPerNativeUnit":0.01,"axes":"x-right,y-up,z-forward"}. Example scale is illustrative, not verified Xsens units. Preserves native root translation in metres; clocks/court axes remain unsynchronized/uncalibrated. Tested with synthetic BVH fixture only, not Xsens archive. Actual Xsens mapping must be validated from archive.

## P1: stronger models (documentary comparison only)
MotionBERT official https://github.com/Walter0807/MotionBERT : H36M 17 keypoints, variable window up to 243 frames, published H36M-SH fine-tuned MPJPE 37.2mm; Lite and mesh/action tasks. MotionAGFormer https://github.com/TaatiTeam/MotionAGFormer : XS 27 frames/2.2M parameters, S 81/4.8M, B 243/11.7M. Prefer S for first research comparison of compute vs temporal context, then MotionBERT-Lite. Published H36M figures are not SWOOSH metrics. No checkpoint obtained or inference run. Check training data and model-weight rights independently of code license. Evaluate frozen models on identical camera observations, coordinate normalization and joint convention, with same support, independent pose ground truth, root-relative/absolute MPJPE, elbow/knee angle MAE, coverage, dropout/occlusion and compute cost. No global selection without test.
 
## Remaining P1/P2
- Full personalization: independent calibrated subject segment measurements, shoulder/pelvis widths, joint ranges, root motion/foot state and held-out verification; current BVH rest proportions are virtual calibration, not real user capture.
- Digital Human: separate identity-specific rigged mesh with consented player appearance (licensed for pros), rotation solve, skinning, IK, realistic clothing/face, uncertainty-aware rendering. No mesh/likeness/overlay implementation in V0.6. Maintain independent visual acceptance gates in ANATOMY.md. Compare professional with matched shot context, not one universal pose.
 
## Reproduce
```sh
node test-sequence-fusion.js
node test-neural-mocap.js
node run-sequence-fusion.js /path/to/cmu-mocap /tmp/shadow-v06
```
Tests executed using committed source in JS module harness; native Node/browser not run. Source BVH recordings not redistributed. All new code remains in swoosh/shadow-hero.
