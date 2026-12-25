# SWOOSH-500 cloud federation (proposal, not deployed)

> **Обновление 25.12.2026:** [единый актуальный контракт непрерывного обучения](../docs/SWOOSH-CONTINUOUS-LEARNING.md). Ниже сохранён исторический снимок; текущие статусы и приоритеты определяются новым документом. Kaggle и Modal реально использованы, V2 обучен экспериментально; автономная цепочка Supabase и независимый полный счёт пока не подтверждены.


Base: c8b6aca. Preserve existing rights-aware catalogue, review and calibration. No Mac dependency. No paid fallback, no quota evasion, no credentials in Git.

## Control plane
One private coordinator owns the existing SQLite database initially; remote workers never mount or copy SQLite. Expose authenticated HTTPS claim, heartbeat, complete and fail endpoints. Later migrate to PostgreSQL if necessary. Use scoped per-worker credentials, expiring leases, atomic claims and idempotent result commits. Separate owner/reviewer/worker roles. Store media and checkpoints in private object storage, not Git. Do not deploy until all provider terms, quotas and billing controls are verified.

## Provider roles
Kaggle: finite GPU batches via supported notebook/API mechanisms where permitted. Colab: interactive fallback only, no unattended keepalive. GitHub Actions: CI and small permitted CPU tasks, not bulk media hosting. Supabase/Cloudflare: candidate control plane/storage, subject to quota and terms. Hugging Face: private approved model artifacts. One legitimate account per service/user, no rotation to bypass limits. Default provider state disabled; missing or expired quota evidence blocks dispatch. Explicit zero-cost ceilings on compute, storage, transfer, API and scheduling; stop before exhaustion. Provider-specific usage ledger and conservative reservations.

## PLAI
Source https://vkvideo.ru/@plai.sport. Existing VK discovery and owner manifest are authoritative. Obtain authorized originals from PLAI via owner export or supported download API with explicit processing/training rights. Never infer permission from public visibility. Download directly on remote CPU worker using existing providers.py security checks. If no authorized original, metadata_only. Verify size and SHA256, deduplicate, cache privately within retention limits. No Mac relay. Preserve revocation and propagate to derivatives, dataset versions and model eligibility.

## DAG
discover -> authorize -> download -> screen -> dedup -> segment -> track -> propose_review -> adjudicate -> dataset_snapshot -> train -> evaluate -> candidate_model.
Each stage keyed by input hash, stage version, configuration and model hash. Store immutable outputs and checkpoint every bounded chunk. A worker gets only stage-specific scoped input references, never owner tokens. On timeout, retry from last verified checkpoint with bounded retries; reject stale lease results. Recheck rights at claim and commit. Keep full match boundaries and group all related cameras/replays in one split. Screen CPU windows for match, training, warmup, highlight, non-game, unknown; do not discard uncertain clips automatically. GPU inference runs only after screening. Train and validation separated by match/event; locked independent test never feeds training. Human review remains private unless public rights and masking explicitly approved. No automatic model promotion.

## API contract proposal
POST /api/worker/claim: worker_id, capabilities, provider; returns job_id, stage, lease, expires, input_refs, input_hash, config_hash or waiting reason.
POST /api/worker/heartbeat: job_id, lease, progress, usage.
POST /api/worker/complete: job_id, lease, output_refs, output_hash, usage.
POST /api/worker/fail: job_id, lease, safe_error_code.
All endpoints authenticated, bounded, transactional; no arbitrary URL fetching. Validate outputs and actual rights before accepting. Expired leases cannot revive. Reserve quota before claim; account failed attempts too.

## Acceptance gates
1. Mock two remote workers claiming concurrently; no duplicate valid lease, stale results rejected.
2. Missing quota, exhausted quota and revoked rights block processing.
3. Authorized PLAI original downloads remotely with Mac off; hash verified.
4. Interrupted GPU batch resumes from verified checkpoint.
5. Screening audit measures false rejection and duplicate leakage.
6. Review correction enters versioned train dataset only; locked test unchanged.
7. Candidate evaluated against independent full-match score, event precision/recall and coverage; no promotion without owner approval.

First implementation: coordinator API + tests, provider registry and budget ledger, one real authorized PLAI download, one Kaggle batch. Current document is architecture only; no provider accounts, deployment, live download or GPU training verified.
