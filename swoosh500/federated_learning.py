"""Connect leased learning execution to a provider-neutral remote checkpoint store."""
from .cloud_learning_stage import learning_handler
from .remote_checkpoint import download, upload
from .cloud_executor import run_batch

def remote_handler(root, store, train, authorize, provider):
    local = learning_handler(root, train, authorize, provider)
    def handle(job, lost):
        permit = authorize(provider, job)
        import time
        if (permit.get("max_charge_usd") != 0 or permit.get("overage_blocked") is not True
                or not time.time() < permit.get("expires", 0) <= time.time()+86400):
            raise PermissionError("zero budget not verified")
        job = dict(job)
        if lost.is_set():
            raise RuntimeError("lease lost")
        previous = job.get("checkpoint_id")
        if previous:
            job["checkpoint"] = download(store, root, previous)
        elif job.get("checkpoint"):
            raise ValueError("remote checkpoint id required")
        result = local(job, lost)
        if lost.is_set():
            raise RuntimeError("lease lost")
        upload(store, root, result["checkpoint"])
        if lost.is_set():
            raise RuntimeError("lease lost")
        return result
    return handle

def run_learning_worker(queue, root, store, train, authorize, provider, max_jobs=1):
    return run_batch(queue, {"train": remote_handler(root, store, train, authorize, provider)}, max_jobs=max_jobs)
