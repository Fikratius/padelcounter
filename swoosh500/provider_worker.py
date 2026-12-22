"""Common cloud worker entrypoint. No credentials or quota assertions in source."""
import os
import time
from pathlib import Path
from .supabase_queue import Queue
from .remote_checkpoint import SupabaseObjects
from .federated_learning import remote_handler
from .cloud_executor import run_batch
from .pari_worker import evaluate
from .temporal_trainer import train as temporal_train

def run(provider, train, authorize, root, max_jobs=1):
    if provider not in ("kaggle","modal"):
        raise ValueError("unsupported provider")
    if os.environ.get("SWOOSH_CLOUD_WORKER") != "1":
        raise PermissionError("cloud execution not enabled")
    store = SupabaseObjects(os.environ["SUPABASE_URL"],
                            os.environ["SWOOSH_STORAGE_TOKEN"],
                            os.environ["SWOOSH_CHECKPOINT_BUCKET"])
    queue = Queue(provider+"-01")
    def pari(job, lost):
        permit = authorize(provider, job)
        if (permit.get("max_charge_usd") != 0 or permit.get("overage_blocked") is not True
                or not time.time() < permit.get("expires", 0) <= time.time()+86400):
            raise PermissionError("zero budget not verified")
        return evaluate(job, lost)
    handlers = {"train": remote_handler(Path(root), store, train or temporal_train, authorize, provider),
                "pari_evaluate": pari}
    return run_batch(queue, handlers, max_jobs=max_jobs)
