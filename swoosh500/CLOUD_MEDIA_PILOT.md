# Cloud media pilot — 2026-12-22

> **Обновление 25.12.2026:** [единый актуальный контракт непрерывного обучения](../docs/SWOOSH-CONTINUOUS-LEARNING.md). Ниже сохранён исторический снимок; текущие статусы и приоритеты определяются новым документом. Kaggle и Modal реально использованы, V2 обучен экспериментально; автономная цепочка Supabase и независимый полный счёт пока не подтверждены.


V3 public catalog: channel reports 3247 videos; 47 unique video IDs extracted. V4: yt-dlp metadata success for three IDs. User confirmed rights for use; public redistribution not enabled.

V5 private Kaggle notebook filippgezalov/swoosh-cloud-probe: video-227334855_456242150 downloaded directly from VK. 327186936 bytes, duration 1847.465 s, H264 1920x1080 ~30fps, SHA256 1acc24028c263c7943b1c4b0fbe0dfe5ed2086ab21994ba00eed31358e2f6feb. Total job measured 49.96 s. Only JSON retrieved locally. Preserve V5 output; no bulk download yet.

Separate private CPU notebook filippgezalov/swoosh-screen-pilot V1 submitted, internet disabled, kernel source cloud-probe. Checks SHA256 and extracts eight 12-second windows at 640px width and 5fps. Classification remains unknown_pending_review; no automatic classifier or training verified. Dependency transfer and screening completion pending.

Storage: private Kaggle outputs are pilot storage, not a durable multi-provider archive. Future permanent catalog and artifact storage require quota, billing and privacy verification. No second provider or coordinator deployed. No GPU jobs submitted.
