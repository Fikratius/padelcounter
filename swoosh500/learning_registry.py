"""Portable registry manifest validation; storage and scheduling are separate."""
import hashlib
import json
import re

KINDS = {"dataset", "model", "checkpoint", "evaluation"}
SHA = re.compile(r"[0-9a-f]{64}")
COMMIT = re.compile(r"[0-9a-f]{40}")

def manifest_id(record):
    validate(record)
    return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

def validate(record):
    kind = record["kind"]
    if kind not in KINDS or record.get("schema_version") != 1:
        raise ValueError("invalid schema")
    if not COMMIT.fullmatch(record["code_commit"]):
        raise ValueError("invalid code commit")
    for field in ("config_sha256", "environment_sha256"):
        if not SHA.fullmatch(record[field]):
            raise ValueError(field)
    if kind != "dataset" and not SHA.fullmatch(record["dataset_id"]):
        raise ValueError("dataset_id")
    for parent in record.get("parents", []):
        if not SHA.fullmatch(parent):
            raise ValueError("invalid parent")
    artifacts = record["artifacts"]
    if not artifacts:
        raise ValueError("empty artifacts")
    names = set()
    for a in artifacts:
        name = a["name"]
        if not name or "/" in name or "\\" in name or name in (".", "..") or name in names:
            raise ValueError("invalid artifact name")
        names.add(name)
        if not SHA.fullmatch(a["sha256"]) or type(a["bytes"]) is not int or a["bytes"] <= 0:
            raise ValueError("invalid artifact")
    if kind == "dataset":
        groups = record["split_groups"]
        seen = set()
        for split in ("train", "validation", "test"):
            ids = set(groups[split])
            if seen & ids:
                raise ValueError("split leakage")
            seen.update(ids)
    if kind == "checkpoint":
        if type(record["global_step"]) is not int or record["global_step"] < 0:
            raise ValueError("invalid step")
        required = {"weights", "optimizer", "scheduler", "rng", "data_cursor"}
        if not required <= {a.get("role") for a in artifacts}:
            raise ValueError("incomplete resume state")
    return True
