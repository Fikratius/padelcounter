# Backward validation 03: source camera recalibration
2026-12-14. Research only; original four B0224/OV9281 cameras, 2+2 under
the net tape, remain fixed. This is source-view calibration for simulation,
not calibration of the actual product.

Static landmarks are approximate manual measurements from the Panasonic
frame at 30 s and the original GoPro initial frame. Exclude ambiguous
floor-material edges and occluded far-left service endpoint. Seven landmarks
were held out from candidate fitting, but reused in model selection. Nominal
court dimensions are not independently surveyed. No ball or winner labels
used in calibration. The legacy calibration is unchanged.

Run source_recalibration.py, court_recalibration_ab.py and
court_joint_calibration.py in benchmark/source_vision to reproduce the
static comparisons. Recalibrated_replay_export.py re-triangulates previously
selected original image pairs, restores candidate pairs in the predetermined
point 36 diagnostic window, and reprojects player foot positions from saved
boxes. It does NOT re-run candidate detection or full 2D hypothesis fusion.
The full latest_mht_score.js replay was performed twice with the same
experimental racket filter and the unchanged virtual camera geometry.
No known winner was used as a scoring input.

| Metric | Legacy replay (terminal recovery 52) | Pinhole | Joint 0.4 |
|---|---:|---:|---:|
| Frames | 219402 | 219402 | 219402 |
| Source pairs | 11839 | 11789 | 11787 |
| Source pairs passing physical-audit raw gate | 8317 | 10234 | 9687 |
| Virtual ray frames | 9902 | 9440 | 9428 |
| Virtual stereo frames | 7151 | 6565 | 6460 |
| Selected MHT frames | 5155 | 4667 | 4595 |
| Confirmed points | 0 | 0 | 0 |

All 16 additional pairs in point 36 pass geometry with either new calibration;
three previously selected pairs in its diagnostic window fail new geometry.
No confirmed points. The full independent match reference is incomplete.
Joint calibration reduces held-out static 3D RMS from 0.826 to 0.255 m,
vertical RMS from 0.224 to 0.061 m. These errors remain too large to certify
ball-floor contacts. Do not select or promote a model solely by ray count.
Next: improve independent static landmark validation and uncertainty,
then complete raw-track fusion, reproject into the fixed SWOOSH geometry,
and repeat 04, 06, 07 before moving to 02.
