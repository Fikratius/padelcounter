"""Common cloud worker entrypoint. No credentials or quota assertions in source."""
import os
from pathlib import Path
from .supabase_queue import Queue
from .remote_checkpoint import SupabaseObjects
from .federated_learning import run_learning_worker

def run(provider, train, authorize, root, max_jobs=1):
    if provider not in ("kaggle","modal"):
        raise ValueError("unsupported provider")
    if os.environ.get("SWOOSH_CLOUD_WORKER") != "1":
        raise PermissionError("cloud execution not enabled")
    store = SupabaseObjects(os.environ["SUPABASE_URL"],
                            os.environ["SWOOSH_STORAGE_TOKEN"],
                            os.environ["SWOOSH_CHECKPOINT_BUCKET"])
    queue = Queue(provider+"-01")
    return run_learning_worker(queue, Path(root), store, train, authorize,
                               provider, max_jobs=max_jobs)
