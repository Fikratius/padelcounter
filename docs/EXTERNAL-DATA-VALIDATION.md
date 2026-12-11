# External data validation protocol

## Dataset registry
- PadelTracker100 v2, DOI 10.5281/zenodo.17020011, CC BY 4.0 annotations:
  https://zenodo.org/records/17020011
- Original v1 archive, DOI 10.5281/zenodo.14653706:
  https://zenodo.org/records/14653706
- Data paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC12926558/
- PADELVIC: https://github.com/UPC-ViRVIG/PadelVic (research use; verify individual asset terms).
- CVPR 2024 multimodal hit detection: https://openaccess.thecvf.com/content/CVPR2024W/CVsports/papers/Decorte_Multi-Modal_Hit_Detection_and_Positional_Analysis_in_Padel_Competitions_CVPRW_2024_paper.pdf

## Proposed split
Use the WPT male final for development and female final as held-out evaluation.
Do not tune on the held-out match; if previously viewed or tuned, record contamination
and obtain another independent match. Two matches cannot establish broad generalization.
Panasonic remains a development regression set, not independent validation.

## Ball benchmark
Run from the repository root:
```sh
python3 benchmark/ball_metrics.py /path/to/ball-coco.json /path/to/predictions.json --match-id wpt-female --clock-id clipped-v2 --tolerance 15
python3 -m unittest discover -s benchmark -p 'test_ball_metrics.py'
```
Only use --complete-labels after verifying unlabeled frames are true negatives.
Evaluate in original pixel coordinates at 5, 10 and 15 px, report all thresholds.
The prediction clock and IDs must match the specific clipped video and label version.
Never feed reference coordinates into the detector being evaluated.
Reference ball centers are bounding-box centers, not independently measured 3D positions.

## Shot benchmark
Use benchmark/event_metrics.py on independently normalized frame/time events.
Evaluate serve and each shot class at fixed 0.1, 0.2 and 0.5 second tolerances.
Preserve unknown side and player identity as unknown.
Verify CSV columns and frame clock against the actual downloaded data before conversion.

## Model comparison
Compare independent per-frame detection, temporal detection (TrackNet family),
and pose-supported contact estimation. Freeze configuration before held-out evaluation.
Include model/checkpoint identity, source provenance, frame coverage, input resolution,
hardware, latency, errors and abstentions. A broadcast view is not a net-mounted view.
Do not claim transfer to physical cameras without a separate calibrated prototype test.

## Data handling
Keep external videos, labels and model weights outside Git unless redistribution rights
are verified. Record checksums and attribution. Annotation license does not automatically
grant rights to broadcast footage. Do not copy upstream code without license review.

## Current status
The ball evaluator and fixture tests have been added. Actual archive contents and
model predictions have not yet been evaluated. No training or new real-match score
accuracy is claimed.
