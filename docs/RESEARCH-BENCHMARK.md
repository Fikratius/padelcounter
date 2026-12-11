# SWOOSH research and validation register

## Sources
- PadelTracker100: https://zenodo.org/records/17020011 (CC BY 4.0); labels.zip MD5 8f8e6ab3fd520c7bbeae9eff9b396265; scripts.zip MD5 2fffe260ac8f0fe4dce254af423027b6. Approx 100k frames, two WPT finals, shot types including serve. Video availability must be verified separately.
- PADELVIC: https://github.com/UPC-ViRVIG/PadelVic (research only). Panasonic original and synchronized cameras; Xsens BVH; synthetic GT positions; derived player XLSX/pose JSON are sample, non-robust estimates, not independent truth.
- Padel Analyzer: https://github.com/jpliem/padel_analyzer ; reviewed README and scripts/convert_padeltracker100.py. Reported held-out ball P/R at 15px: 63.5/63.5% at confidence .3, 70/53.9% at .5. These are upstream claims, not SWOOSH measurements. Synthetic-trained model reportedly failed on real footage. Converter reads COCO bbox and frame IDs; avoid temporal leakage and category fallback.
- Padex: https://github.com/rondo-labs/Padex (GPL-3.0). TrackNet/Kalman, YOLO/ByteTrack, pose-based shot classification. Evaluate separately; do not copy code into SWOOSH without licensing review.
- https://github.com/FilDro/padel-cv-pipeline : TrackNetV4 candidate.
- https://github.com/andresgilvicente/padel-ai-system : serve legality candidate.
- https://doi.org/10.1109/CVPRW63382.2024.00335 : audio/video hit spotting; audio evidence optional, not assumed present.

## Evaluation
Compare identical source clips, clock, resolution and held-out labels. Split by match/camera session, avoid overlapping windows and test-set tuning. Measure ball precision/recall at declared pixel tolerance, player IDF1, serve/point event F1 at 0.5s, side accuracy, full-match score, latency and resource usage. Do not rank methods until measured. Separate event detection from legality and scoring. No labels enter prediction pipeline.
Use benchmark/event_metrics.py for event scoring; input events use matchId, clockId, complete, events[{kind,t,side}]. Partial truth suppresses precision and F1. Candidate serves must not be automatically treated as legal.
## Current blockers
Dataset archive download from execution sandbox failed DNS; remote desktop offline; no GPU or original video present in sandbox. No model inference, full data acquisition or full Panasonic replay performed. Previous archived replay: 59 windows, 540.46/4388.04 s, one of five reference points. No new measured score.
