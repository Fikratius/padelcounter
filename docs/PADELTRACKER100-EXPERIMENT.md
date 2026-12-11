# PadelTracker100 model experiment

Full V2 labels were downloaded and MD5 verified in Actions run 48845317715. The actual ball files contain 99,822 image rows, 65 fewer than the published frame count; 62 image rows have multiple ball annotations. The evaluator maps original frame filenames explicitly, excludes missing/multi-ball frames and reports them. No unlabeled frame is silently turned into a verified negative.

The original V1 archive acquisition and initial CPU probe were started in run 48845514770 (7.1 GB archive checksum before inference, 300 frames per match at 30-frame step). The first run uses the earlier strict evaluator; if it rejects a match, prediction journals written before evaluation can be reevaluated with the new ambiguity-aware evaluator. No model result is asserted until run outputs are inspected. GitHub-hosted runner storage is temporary; the raw video archive is not committed or published.

```sh
python benchmark/padeltracker-inventory.py labels.zip labels-inventory.json
python benchmark/padeltracker-model-probe.py padel-data-labels.zip reports --limit 300 --step 30 --yolo
python benchmark/padeltracker_csv.py tracknet.csv reports/2022_BCN_FinalM_1-predictions.json tracknet-normalized.json --name tracknetv3
python benchmark/padeltracker_compare.py labels/2022_BCN_FinalM_1_ball.json tracknet-normalized.json tracknet-metrics.json --match-id 2022_BCN_FinalM_1 --expected-frames 53953
```

For full CPU color-motion evaluation use --limit 0 --step 1 without --yolo; actual runtime depends on hardware. TrackNet V3 and WASB checkpoint sources are registered in model-catalog.json. They are not yet executed here. Use contiguous input clips for temporal models and compare their output only on the common sampled frame IDs. Record actual scale, clock and checkpoint hash. The CSV converter accepts TrackNet-style Frame/Visibility/X/Y data; WASB requires upstream output normalization into the same JSON contract. Do not select a model from published benchmark numbers on different sports. Both WPT matches have been inspected during development; independent generalization requires a new match. No 3D or final-score claim follows from 2D ball localization.
