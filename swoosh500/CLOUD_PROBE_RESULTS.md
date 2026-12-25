# Kaggle cloud probe — 2026-12-22

> **Обновление 25.12.2026:** [единый актуальный контракт непрерывного обучения](../docs/SWOOSH-CONTINUOUS-LEARNING.md). Ниже сохранён исторический снимок; текущие статусы и приоритеты определяются новым документом. Kaggle и Modal реально использованы, V2 обучен экспериментально; автономная цепочка Supabase и независимый полный счёт пока не подтверждены.


Private notebook: https://www.kaggle.com/code/filippgezalov/swoosh-cloud-probe

## Verified
- Kaggle CLI 2.2.6 authenticated and listed owner notebooks.
- V1 submitted via API, RUNNING then COMPLETE; output retrieved via API.
- Cloud Python 3.13.18, FFmpeg present, 20,940,562,432 bytes free. Google HTTP 200; PLAI urllib redirect loop.
- V2 COMPLETE: Playwright installation and chromium --with-deps both exit 0. Browser opened PLAI HTTP 200 with title Видеозаписи plai.sport; zero matching video links.
- V3 submitted and RUNNING at last check: bounded scrolling, public page text, screenshot and XHR status/path diagnostics.

## Limits and next gates
CPU-only probes; no GPU training, authorized media download, central coordinator deployment or second provider verified. Do not treat HTTP 200 as successful catalog extraction. Do not bypass login or access controls. Prefer supported VK metadata API and authorized owner originals; public visibility is not training permission. No credentials in Git. Existing architecture in CLOUD_FEDERATION.md remains authoritative. Local CLI is a bootstrap controller only, not a production scheduler. Next: inspect V3 output, implement and test coordinator leases and provider budget enforcement, then connect a second provider with verified zero-cost controls.
