# Camera module selection and optical sensitivity

16 manufacturer-listed models, including compact MIPI, USB3, PCIe and industrial CXP/10GigE reference cameras. See camera-catalog.json for model URLs, advertised modes and available dimensions. Catalog is a shortlist, not an exhaustive market inventory or verified mechanical BOM.

## Reproduction
```sh
node research/optics-lab/asymmetric.js /tmp/asymmetric.json
node research/optics-lab/noise-ab.js /tmp/noise.json
node research/optics-lab/camera-model-ab.js /tmp/cameras.json
node research/optics-lab/native-fps.js /tmp/native-fps.json
```

576 layouts (16 cameras x 4 baselines x 3 horizontal FOVs x 3 yaw values) on seed 42, then 64 selected layouts at each camera's listed FPS capped at 120, on seed 137. Twelve additional runs at listed >120 FPS on 30/40 cm. Per-frame synthetic ball localization via current triangulate module, true projected centers, bounded uniform pixel noise ±0.5 and ±1.5 px, five-ray occlusion, 1 ms modeled exposure, 4px gate. Camera-specific resolution and square-pixel ideal rectilinear FOV; vertical FOV derived from aspect ratio. This differs from earlier independent horizontal/vertical FOV tests. No actual optics availability, image circle, modulation transfer, distortion, sensor SNR, Bayer, timing, power or enclosure fit verified. The OV9281 with hypothetical 90° lens is not its stock 110H/90V configuration. Four-camera payload assumes Mono8; actual output may differ.

345 asymmetric configurations and six noisy triangulation/MHT variants are separately saved in asymmetric-results.json and noise-results.json. Symmetric 3840/130° and asymmetric 3840/130°+110°: raw correct within 25 cm under ±1.5px 57.83% and 62.05%, MHT 0.80% and 1.04% respectively. Current MHT does not consume covariance, and discards most noisy raw measurements. This is the urgent software issue; do not infer scoring accuracy from geometric localization.

Recommended prototypes: PHYTEC VM-120-M-M (18x26 mm, 120 fps) for compact MIPI, FRAMOS IMX568 or VC MIPI IMX568 for 5MP MIPI, XIMEA MX051MG-SY-PG4-X2G2-HDR (26.4x26.4x31mm, 133 fps) and MX031MG-SY-X2G2 (218 fps) for compact PCIe test, Basler 10GigE/CXP as lab references. XIMEA MU051MG-SY is 17x17x9.4mm but 48 fps. No purchase recommendation before lens selection, synchronization/host bandwidth verification and CAD envelope/thermal analysis. No physical cameras tested. No actual match scoring test for camera catalog.
