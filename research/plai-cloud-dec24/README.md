# PLAI cloud experiments — 2026-12-24

> **Обновление 25.12.2026:** [единый актуальный контракт непрерывного обучения](../../docs/SWOOSH-CONTINUOUS-LEARNING.md). Ниже сохранён исторический снимок; текущие статусы и приоритеты определяются новым документом. Kaggle и Modal реально использованы, V2 обучен экспериментально; автономная цепочка Supabase и независимый полный счёт пока не подтверждены.


Experimental archive, not production integration. Original PARI weights and referee defaults remain unchanged. All metrics use reconstructed virtual-camera pseudo-labels, not independent ground truth or physical capture. No score certification.

- Ten videos downloaded; first 60 seconds processed per video: 3,270 positive and 15,073 negative candidates; one video yielded none.
- Shadow Adapt: 2,896 training examples; holdout 456242190; F1 0.96198 -> 0.96358.
- Shadow Recall: rejected experiment, F1 0.96198 -> 0.96040 on same holdout.
- Shadow Ten: 12,105 training examples from six videos; holdout 456242455; F1 0.91803 -> 0.93793, misses 24 -> 16, false positives unchanged at 11.
- Modal validation on 456242234: 598 TP, 18 FP, 9 FN; only C1/C2 represented. Retain threshold 0.5 pending further validation.

Kaggle scripts and metadata are snapshots of submitted jobs; Modal scripts expect the existing swoosh-results volume and staged files. Transfer was manually orchestrated via Mac, not autonomous Supabase. Runtime AB script is included as pending, not a validated result. Scoreboard calibration and independent score comparison remain P0. Never feed OCR reference into referee inference. Do not promote these checkpoints without independent review and full match validation.

Reproduce Kaggle jobs using the matching directory and kaggle kernels push; use a new slug and remove id_no for a new job. Modal scripts use modal run with configured account and volume. No raw videos or credentials are included.
