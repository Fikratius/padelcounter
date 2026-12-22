"""Bounded learning handler for the existing leased cloud executor."""
import time
from pathlib import Path
from .checkpoint_transfer import publish, verify

def learning_handler(root, train, authorize, provider):
    if provider not in ("kaggle", "modal"):
        raise ValueError("unknown provider")
    def handle(job, lost):
        permit = authorize(provider, job)
        if (permit.get("max_charge_usd") != 0 or
            permit.get("overage_blocked") is not True or
            not time.time() < permit.get("expires", 0) <= time.time()+86400):
            raise PermissionError("zero budget not verified")
        if lost.is_set():
            raise RuntimeError("lease lost")
        previous = job.get("checkpoint")
        resume = None
        if previous:
            resume = Path(root) / verify(root, previous)
        record, source = train(job, resume, lost)
        if lost.is_set():
            raise RuntimeError("lease lost")
        if record["dataset_id"] != job["dataset_id"]:
            raise ValueError("dataset changed")
        if previous and record["global_step"] <= previous["global_step"]:
            raise ValueError("training did not advance")
        if previous and verify(root, previous) not in record.get("parents", []):
            raise ValueError("missing checkpoint lineage")
        ident = publish(root, record, source)
        return dict(checkpoint_id=ident, checkpoint=record, provider=provider,
                    promotion_eligible=False)
    return handle
