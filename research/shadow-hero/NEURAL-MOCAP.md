# Shadow Hero V0.5 — learned motion prior
## Real motion pilot
Five real CMU BVH recordings fetched from https://github.com/una-dinosauria/cmu-mocap, converted by Bruce Hahne. Data obtained from mocap.cs.cmu.edu; database created with funding from NSF EIA-0196217. CMU terms allow commercial inclusion but prohibit direct resale of data (including converted data); see https://mocap.cs.cmu.edu/. Source recordings not copied into SWOOSH. Experimental checkpoint only; review provenance/rights before shipping.
Training subject IDs 02 (punch/strike), 05 (dance), 06 (basketball dribble); held-out recording subject IDs 144 (Left_Spin_reach001), 143 (Walk Sideways). CMU warns that IDs may refer to the same person, so identity independence cannot be guaranteed. No padel footage here. Dataset blob SHAs in neural-mocap-report.json. BVH forward kinematics, first frame skipped (conversion T-pose), every fourth frame retained, leg-length normalization; 3-frame window. 96 inputs, 32 tanh hidden units, 16 relative-depth outputs, 18 epochs, 3000 augmented training samples. No foundation model, no RGB inference. Weights learned from real mocap, optical observations synthetic.
 
## Results
Orthographic held-out examples 3296/960: normalized root-relative errors .1612 -> .1217 and .1158 -> .0913; elbow errors 17.74 ->12.39 and 12.46 ->5.59 degrees. Not absolute metric court accuracy. Virtual camera tests: 5680 evaluated windows across both recordings, 4 yaw orientations, distances 3/5/7/9m; 5217 accepted (91.85%). Nominal 2+2 geometry, 1px independent noise, no dropout, no physical camera images. Fixed root translation and virtual leg scale 0.8m; no true court locomotion. Relative position/angle improves on accepted windows; absolute depth errors at 7–9m remain ~0.85–1.25m due to noisy stereo pelvis. At 9m ~70% window coverage only. No global model promotion or coaching; compare against full geometry V0.3/V0.4 on identical held-out support next.
 
## Subject calibration
BVH rest hierarchy yields per-segment normalized length profile. Neural optics adapter requires independently supplied average thigh+shin length in metres and declared source. Full independent real-player anthropometry capture and per-segment integration remain unimplemented; no metric validity claim. Preserve actor identity separately from body geometry. No inferred identity assets.
 
## Reproduce
Get the source BVH files from the above mirror (see report); run:
```sh
node test-neural-mocap.js
node run-neural-mocap.js /path/to/cmu-mocap /tmp/shadow-neural
```
 
## Next datasets/model candidates
- PadelVic: four videos and one player Xsens BVH 60fps, all games, 183MB. Research only; commercial use needs permission. https://github.com/UPC-ViRVIG/PadelVic
- MotionBERT and MotionAGFormer: stronger temporal 3D lifting research candidates; verify code, weights and training-data licenses separately. No pretrained weights downloaded or run.
- AMASS / Human3.6M: noncommercial/academic restrictions, do not train product weights on them without permissions. https://amass.is.tue.mpg.de/license.html ; https://vision.imar.ro/human3.6m/eula.php
- Own consented padel capture: prioritize synchronized independent mocap and actual four-camera frames, calibration, subject-disjoint validation, occlusions, strikes and jumps.
 
Next: replace framewise stereo pelvis with robust full-sequence scale/foot/contact-aware root fit; integrate learned local limb depths as soft priors into observation-constrained anatomy; measure paired angle/position error and coverage under dropout; test domain-specific padel motion. Keep identity-specific human mesh and visual validation separate. Hardware and referee unchanged.
