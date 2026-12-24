"""Common cloud worker entrypoint. No credentials or quota assertions in source."""
import os
import json
import hashlib
import time
from pathlib import Path
from .supabase_queue import Queue
from .remote_checkpoint import SupabaseObjects, download
from .federated_learning import remote_handler
from .cloud_executor import run_batch
from .pari_worker import evaluate
from .temporal_trainer import train as temporal_train
from .twin_trainer import train as twin_train
from .scoreboard_cell_review import run as review_cells
from .mht_worker import evaluate as evaluate_mht
from .plai_worker import evaluate as evaluate_plai

def run(provider, train, authorize, root, max_jobs=1):
    if provider not in ("kaggle","modal"):
        raise ValueError("unsupported provider")
    if os.environ.get("SWOOSH_CLOUD_WORKER") != "1":
        raise PermissionError("cloud execution not enabled")
    def storage():
        return SupabaseObjects(os.environ["SUPABASE_URL"],
                               os.environ["SWOOSH_STORAGE_TOKEN"],
                               os.environ["SWOOSH_CHECKPOINT_BUCKET"])
    queue = Queue(provider+"-01")
    def pari(job, lost):
        permit = authorize(provider, job)
        if (permit.get("max_charge_usd") != 0 or permit.get("overage_blocked") is not True
                or not time.time() < permit.get("expires", 0) <= time.time()+86400):
            raise PermissionError("zero budget not verified")
        job = dict(job)
        if job.get("mode") == "pari_fresh_regression":
            ident = job["checkpoint_id"]
            if lost.is_set():
                raise RuntimeError("lease lost")
            record = download(storage(), Path(root), ident)
            weights = [a for a in record["artifacts"] if a["role"] == "weights"]
            if len(weights) != 1:
                raise ValueError("expected exactly one weights artifact")
            job["weights_path"] = str(Path(root) / ident / weights[0]["name"])
            if lost.is_set():
                raise RuntimeError("lease lost")
        result = evaluate(job, lost)
        if lost.is_set():
            raise RuntimeError("lease lost")
        if job.get("mode") == "pari_fresh_regression":
            result["checkpoint_id"] = ident
        return result
    def learn(job, lost):
        return remote_handler(Path(root), storage(), train or temporal_train, authorize, provider)(job, lost)
    def twin_learn(job, lost):
        return remote_handler(Path(root), storage(), twin_train, authorize, provider)(job, lost)
    def cycle(job, lost):
        # Validate evaluation inputs before spending training quota.
        validation = dict(job["validation"])
        if validation.get("mode") != "pari_fresh_regression":
            raise ValueError("fresh PARI validation required")
        for key in ("video_path", "clip_path", "pose_path"):
            if not Path(validation[key]).is_file():
                raise ValueError("missing validation input: " + key)
        trained = learn(job, lost)
        if lost.is_set():
            raise RuntimeError("lease lost")
        validation["checkpoint_id"] = trained["checkpoint_id"]
        validation["id"] = job["id"]
        validation["stage"] = "pari_evaluate"
        checked = pari(validation, lost)
        return dict(training=trained, validation=checked,
                    checkpoint_id=trained["checkpoint_id"],
                    promotion_eligible=False)
    def scoreboard_review(job, lost):
        permit = authorize(provider, job)
        if (permit.get("max_charge_usd") != 0 or permit.get("overage_blocked") is not True
                or not time.time() < permit.get("expires", 0) <= time.time()+86400):
            raise PermissionError("zero budget not verified")
        if lost.is_set(): raise RuntimeError("lease lost")
        raw = json.dumps(job["observations"], sort_keys=True, separators=(",", ":")).encode()
        result = review_cells(json.loads(raw))
        if lost.is_set(): raise RuntimeError("lease lost")
        result.pop("partial", None)
        result["sourceSha256"] = hashlib.sha256(raw).hexdigest()
        return result
    def mht(job, lost):
        permit = authorize(provider, job)
        if (permit.get("max_charge_usd") != 0 or permit.get("overage_blocked") is not True
                or not time.time() < permit.get("expires", 0) <= time.time()+86400):
            raise PermissionError("zero budget not verified")
        return evaluate_mht(job, lost, root)
    def plai(job, lost):
        permit = authorize(provider, job)
        if (permit.get("max_charge_usd") != 0 or permit.get("overage_blocked") is not True
                or not time.time() < permit.get("expires", 0) <= time.time()+86400):
            raise PermissionError("zero budget not verified")
        return evaluate_plai(job, lost, root)
    handlers = {"plai_pilot": plai, "mht_audit": mht, "scoreboard_review": scoreboard_review, "twin_train": twin_learn, "train": learn, "pari_evaluate": pari, "train_and_validate": cycle}
    return run_batch(queue, handlers, max_jobs=max_jobs)
