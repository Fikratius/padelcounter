# Queue readiness

> **Обновление 25.12.2026:** [единый актуальный контракт непрерывного обучения](../SWOOSH-CONTINUOUS-LEARNING.md). Ниже сохранён исторический снимок; текущие статусы и приоритеты определяются новым документом. Kaggle и Modal реально использованы, V2 обучен экспериментально; автономная цепочка Supabase и независимый полный счёт пока не подтверждены.


Modal PostgreSQL connection and EXECUTE privileges for claim_job, heartbeat,
complete_job and fail_job verified remotely. Worker cannot INSERT jobs or CREATE
in schema swoosh. Object storage credentials are not present in the Modal secret.

The actual claim function joins videos, requires processing_allowed, enforces
provider zero-charge quota and expiry, and decrements remaining_jobs on claim.
Its training guard currently names train and dataset only. Apply
queue-training-guard.sql as the database administrator after reviewing the live
function. The migration deliberately fails if the expected clause differs.
Do not enable new training stages before the guard is installed and tested.
No database changes have been applied by this repository commit.
