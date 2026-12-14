# SWOOSH / Shadow Hero — R&D V0

Independent module, branched from swoosh/integrated-vision. No modifications to referee/scoring, camera configuration, or shared build.

## Run
Open index.html in a modern browser with core.js in the same folder (no packages, network or server). Run `node research/shadow-hero/test.js` from repository root for regression checks.

## Scope
Synthetic two-clip comparison, phase alignment anchored to supplied contact, 16-joint coordinate representation, 15 parent-child segments, framewise length retargeting, confidence-gated elbow/knee angle differences, rotating orthographic volumetric preview, overlay/side-by-side/Future You modes, local JSON import. The graphics are stylized capsules, not likenesses or reconstructed anatomy. Future You is a retargeted example, not a validated recommendation. Phase playback is normalized; not real-time speed. No camera inference, stroke classification, racket tracking, or contact detection yet.

## Motion interface v0.1
JSON: {schema:"shadow-motion/0.1",source:"synthetic"|"observed"|"inferred",units:"m",axes:"x-right,y-up,z-forward",contact:number,frames:[{t:number,joints:{pelvis:{xyz:[x,y,z],q:0..1},...}}]}. Joint names in core.js. Times in seconds, strictly increasing; contact inside interval. q is input quality, not a calibrated probability. Inputs must use comparable player-local axes and be pre-oriented; no automatic handedness or court-to-local transform. Missing joints must be supplied as inferred estimates with low quality (or clip rejected). Current framewise length retargeting is provisional: use fixed subject calibration, temporal fitting and foot constraints in V1.

## V1 — real movement & visual likeness
1. Establish independent reference: calibrated Panasonic/GoPro footage + human joint annotations or independent mocap; separate reference from SWOOSH inputs. Reproject to existing 2+2 optics, account for occlusion, resolution and blur. Virtual benchmark is not proof of hardware.
2. Evaluate 2D pose model, triangulation plus temporal/body prior, per-joint uncertainty, coverage by distance and motion phase. Report pixel reprojection and 3D error where independent truth exists. Never treat synthetic data as real-world accuracy.
3. Fit stable subject skeleton and mesh across clips; separate absolute court trajectory, root rotation and articulated pose; implement time alignment constrained by contact uncertainty.
4. Avatar: rigged human mesh with user-specific body proportions, clothing, optional consented smartphone portrait; professional reference only with appropriate rights. Use offline rendering or lightweight WebGL/glTF for client. Evaluate likeness, silhouette fidelity, foot sliding, joint jitter, and occlusion-aware overlay separately. Avoid commercially restricted models until license review.
5. Hero matching: match stroke, handedness, ball trajectory, position and tactical context; coach validates tips. Only show differences above measured uncertainty. Preserve original timing separately.
6. Integration adapter is read-only: calibrated camera metadata, timestamps, player IDs, 2D tracks, ball trajectory/contact events. No impact on referee processing or scores.

## Validation status
Core assertions exercised in JS during creation; standalone node test included. Browser rendering and real footage not yet tested. No measured biomechanical accuracy or validated athlete likeness.
