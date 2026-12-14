# Native Mac integration replay, 2026-12-14

Intel Core i9-9880H, 16 GB RAM, AMD Radeon Pro 5500M 4 GB, macOS 14.8.9, Node 24.11.1. Full archived observation replay completed successfully after the unresolved-racket report-field fix. The committed report is from the corrected replay of net-fov-audit, before the research-only Shadow Hero merge. Reproduce from repository root:

```sh
node benchmark/source_vision/latest_mht_score.js benchmark/source_vision/results/padelvic-49226794704/replay benchmark/source_vision/results/padelvic-49226794704/replay /tmp/swoosh-mac-replay
node tests/full-replay-report.test.js
```

219402 frames, 11827 source positions, 7151 virtual stereo frames, 5151 selected MHT frames, 2425 revisions, zero confirmed points. Score and real score unknown. Original geometry unchanged. This is archived-observation replay, not fresh pixel inference. Neural and embedding weights remain zero in this virtual replay. No verified roster or reference score.

Separate YOLOv8n pilot: original Panasonic at 35 seconds, 3626x1960, person class, imgsz 960, confidence .25, PyTorch 2.2.2, Ultralytics 8.3.40. Four boxes on CPU and on MPS; sequential calls took 1.645 and .124 seconds respectively. The same model instance was used, CPU first, so device placement and warm-up effects need controlled benchmarking. This is not a validated GPU speedup or a full-match player detector. No YOLO player adapter has been integrated into the scoring pipeline.

All fetched branch tips including Shadow Hero are ancestors of the integration branch. Shadow Hero remains independent research, not a referee dependency. Git ancestry does not establish runtime integration or real-world accuracy.
