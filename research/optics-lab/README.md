# SWOOSH Optics Lab — isolated hardware experiment
Branch: swoosh/optics-lab, forked from ac0df4ff8d0d83fbfcaa5d1829de736839325e60. No changes to main or swoosh/rally-serve-engine.

## Reproduce
```sh
node research/optics-lab/sweep.js /tmp/optics-lab-results.json
node research/optics-lab/score-ab.js /tmp/optics-score-results.json
```

Search uses 66 generated points at 20 Hz (6,481 visible-ball timestamps), 432 layouts. Validation uses a different seed, 76 generated points at 60/120/240 Hz. Camera geometry and five-ray mesh/player occlusion come from existing stand. Vertical FOV is fixed 90°, rectilinear projection independently sets horizontal FOV. The camera height is measured above court, not overall enclosure size. A 30 cm baseline is optical center separation, not total width.

Proxy usable stereo requires both same-side views, at least 3 of 5 unoccluded rays in each, projected minimum axial diameter >=4 px, modeled exposure blur <= diameter, angular separation sin(theta)>=.015 and conservative uncertainty <=.25 m, assuming 0.5-pixel angular error. All thresholds provisional. No actual image sensor, optics MTF, exposure SNR, reflection or detector false-positive model. The lab tests physical plausibility, not detector recall.

At validation 120 Hz, baseline 11.96% proxy-usable stereo; 2560x1600, 110°, 30 cm, 76 cm height, zero yaw gives 72.79%; 3840x2400, 130°, same geometry gives 77.08%. Terminal window proxy 0%, 38.86%, 61.14% respectively. Raw four-camera monochrome bandwidth 491.52, 1966.08, 4423.68 MB/s respectively. These are engineering comparisons, not feasible sensor SKUs or performance promises.

## Existing legacy optical referee
Separate score-ab run (seed 137, 76 points, 120 fps) includes ideal quantization, individual pixel/occlusion/blur gates, then bounded deterministic ±0.5 px noise. Correct requires physical winner side and event time within 0.75 s. No verified sensor witnesses are supplied to FIP; this is the legacy point-end channel only. More stereo observations did NOT automatically produce more correct decisions. With pixel gates and noise, baseline and 2560 variants produced no correct decisions; 3840 variant produced one. No wrong side/time in that particular simulated set; many abstentions. This result prioritizes robust temporal inference and event calibration rather than a premature camera purchase.

Files: results.json = compact geometry results; search-grid.csv = all 432 search layouts; score-results.json = point-level legacy results. Next: calibrated lens model, several real source tracks, finite exposure/photometric noise and realistic false candidates; compare against current unified engine without promoting advisory events into points. No hardware fabrication or production changes.
