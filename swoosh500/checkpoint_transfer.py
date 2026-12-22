"""Provider-neutral checkpoint transport using a shared private artifact directory."""
import hashlib
import json
import os
import tempfile
from pathlib import Path
from .learning_registry import manifest_id

def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def verify(root, record):
    ident = manifest_id(record)
    if record["kind"] != "checkpoint":
        raise ValueError("expected checkpoint")
    for artifact in record["artifacts"]:
        path = Path(root) / ident / artifact["name"]
        if not path.is_file() or path.stat().st_size != artifact["bytes"] or digest(path) != artifact["sha256"]:
            raise ValueError("checkpoint integrity failure")
    return ident

def publish(root, record, source):
    ident = manifest_id(record)
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    target = root / ident
    if target.exists():
        return verify(root, record)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / ident
        stage.mkdir()
        for artifact in record["artifacts"]:
            import shutil
            shutil.copyfile(Path(source) / artifact["name"], stage / artifact["name"])
        verify(tmp, record)
        (stage / "manifest.json").write_text(json.dumps(record, sort_keys=True))
        try:
            os.rename(stage, target)
        except OSError:
            if not target.exists():
                raise
    return verify(root, record)
