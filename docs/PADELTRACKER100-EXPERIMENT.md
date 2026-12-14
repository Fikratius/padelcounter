# PadelTracker100 model experiment

[Five-method follow-up: YOLOv8n Padel](../benchmark/padeltracker100-results/yolo-padel/REPORT.md) hit 326/355 at 10 px, or 193/214 after excluding estimated train and validation frames. Both matches overlap training; this is not a held-out evaluation. The original four-method run is preserved below.

[Run 48965052212](https://github.com/Fikratius/padelcounter/actions/runs/48965052212) at f198a47 completed all four detectors. [Raw timing, weight hashes and metrics](../benchmark/padeltracker100-results/comparison.json) and [independent V2 audit](../benchmark/padeltracker100-results/audit.json) accompany the two prediction journals.

[Отчёт на русском с примерами](../benchmark/padeltracker100-results/REPORT.md) · [Покадровые результаты CSV](../benchmark/padeltracker100-results/frames.csv)

## Results on sampled frames

A hit is a predicted center within the given radius of the Ball box center at 1920 × 1080. Each singly labeled frame counts once, including frames where the detector abstained. The pooled rate weights frames equally, not matches.

| Detector | ≤5 px | ≤10 px | ≤15 px | Men ≤10 / 103 | Women ≤10 / 252 | Wrong >10 | No center | CPU ms/target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TrackNetV3 detector | 228 | 277/355 (78.0%) | 299 | 74 | 203 | 45 | 33 | 3608.7 |
| WASB Tennis | 183 | 219/355 (61.7%) | 235 | 62 | 157 | 26 | 110 | 1278.4 |
| Color Motion | 83 | 99/355 (27.9%) | 102 | 29 | 70 | 15 | 241 | 8.8 |
| YOLOv8n COCO | 44 | 52/355 (14.6%) | 53 | 14 | 38 | 11 | 292 | 323.8 |

TrackNetV3 led both matches. At displacements ≥20 px since the previous frame, it hit 88/125 vs 58/125 for WASB. Using Color Motion only when TrackNetV3 abstained added 9 hits and 2 wrong centers (286/355, 80.6%). This rule was selected after inspecting results; validate on a new match.

Both WPT Barcelona finals were used in development. From 99,887 frames we sampled 300 per video uniformly from frame 8 to N−2, zero-based. Of 600 targets, 355 had one ball annotation, 244 were unlabeled, one was missing (men's frame 368) and none were ambiguous. The men's last ball label is at 21,472. Unlabeled frames are not verified negatives; precision and F1 are withheld.

TrackNetV3 uses eight contiguous frames and an offline median background from 31 frames across the recording, potentially including future frames. No InpaintNet or temporal ensemble. WASB takes three frames, Color Motion two, YOLO one. Timings cover detector-specific work on all 600 targets (two PyTorch threads), excluding shared decode, setup and background estimation. They are not device FPS. This measures 2D localization, not continuous tracking, line calls or scoring.

## Reproduce

Data: Roberto Bada-Nerín et al., PadelTracker100 ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), [V1 videos](https://zenodo.org/records/14653706), [V2 labels](https://zenodo.org/records/17020011). Ball label files were byte-identical across versions. See the [workflow](../.github/workflows/padeltracker-comparison.yml) for inference and pinned sources.

To verify the saved outputs with Python 3.12 and no ML dependencies, use the original V2 labels ZIP (MD5 8f8e6ab3fd520c7bbeae9eff9b396265):

```sh
cp -R benchmark/padeltracker100-results audit-copy
python3.12 benchmark/padeltracker_audit.py audit-copy labels-v2.zip
diff benchmark/padeltracker100-results/audit.json audit-copy/audit.json
```

The audit reconstructs target indices and checks metrics per match against the original run. It writes audit.json and frames.csv in the supplied directory.

## Earlier probes and conversion utilities

Full V2 labels were downloaded and MD5 verified in Actions run 48845317715. The actual ball files contain 99,822 image rows, 65 fewer than the published frame count; 62 image rows have multiple ball annotations. The evaluator maps original frame filenames explicitly, excludes missing/multi-ball frames and reports them. No unlabeled frame is silently turned into a verified negative.

```sh
python benchmark/padeltracker-inventory.py labels.zip labels-inventory.json
python benchmark/padeltracker-model-probe.py padel-data-labels.zip reports --limit 300 --step 30 --yolo
python benchmark/padeltracker_csv.py tracknet.csv reports/2022_BCN_FinalM_1-predictions.json tracknet-normalized.json --name tracknetv3
python benchmark/padeltracker_compare.py labels/2022_BCN_FinalM_1_ball.json tracknet-normalized.json tracknet-metrics.json --match-id 2022_BCN_FinalM_1 --expected-frames 53953
```
