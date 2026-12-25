"""Plan (never claim) PLAI batches from archival evidence and a private worker snapshot.

Use --root only on the worker's private volume. The plan is not an authorization,
proof of remote absence, checksum validation, or a replacement for worker guards.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
import math
from pathlib import Path
import re
import sqlite3

from . import catalog


HERE = Path(__file__).resolve().parent
VK_ID = re.compile(r"-227334855_[1-9][0-9]*")
SHA = re.compile(r"[0-9a-f]{64}")
# CLOUD_MEDIA_PILOT.md V5, and swoosh-plai-twin-new-pilot.py (video, not crops).
KNOWN = {
    "-227334855_456242150": "1acc24028c263c7943b1c4b0fbe0dfe5ed2086ab21994ba00eed31358e2f6feb",
    "-227334855_456242152": "0b538471853d0deb6719af6bcadceb0dab3d3cfb4ff6c26aeb32114b69e6c401",
}


def archive():
    """Preserve the seed order. Screen hashes identify frames, never originals."""
    seeds = json.loads((HERE / "kaggle/plai-ten-v2/catalog.json").read_text())
    screen = HERE.parent / "research/plai-cloud-dec24/scoreboard-screen/screen.json"
    rows = []
    for row in json.loads(screen.read_text()):
        duration = row["duration"]
        if not math.isfinite(duration) or duration <= 0 or not all(
                SHA.fullmatch(s["frameHash"]) and 0 <= s["t"] < duration for s in row["samples"]):
            raise ValueError("invalid screen evidence")
        rows.append(dict(id=row["video"].removesuffix(".mp4"), duration=duration,
                         frameHashes=len(row["samples"]), source="scoreboard-screen"))
    runs = json.loads((HERE / "results/cloud-runs-20261222.json").read_text())["runs"]
    modal, = (r for r in runs if r.get("video") == "-227334855_456241847")
    rows.extend([dict(id="-227334855_456242150", duration=1847.465, frameHashes=0, source="kaggle-probe"),
                 dict(id=modal["video"], duration=modal["duration"], frameHashes=0, source="modal-pilot")])
    known = {**KNOWN, modal["video"]: modal["sha256"]}
    seen = {r["id"] for r in rows}
    if (len(set(seeds)) != len(seeds) or not all(VK_ID.fullmatch(x) for x in seeds)
            or not set(known) <= seen <= set(seeds) or len(seen) != len(rows)
            or not all(SHA.fullmatch(x) for x in known.values())):
        raise ValueError("inconsistent archive")
    for row in rows:
        row["reportedSha256"] = known.get(row["id"])
    priority = [x for x in seeds if x not in seen]
    return dict(seedCount=len(seeds), screenedCount=len(rows)-2, pilotCount=2,
                frameHashes=sum(r["frameHashes"] for r in rows), recordings=rows,
                unverifiedCount=len(priority), priority=priority)


def _manifest(root, alias):
    """One current snapshot per source. Never return its locators in a plan."""
    try:
        doc = catalog.read_inventory(root / "manifests", alias)
        if len(doc["items"]) > 1000:
            return {}
        items = {}
        for item in doc["items"]:
            key = str(item["id"]), str(item["version"])
            if key in items or not isinstance(item.get("rights", {}), dict):
                return {}
            if not item.get("asset") or item.get("rights", {}).get("process") is not True:
                items[key] = None
                continue
            asset = doc["assets"][item["asset"]]
            if (type(asset["bytes"]) is not int or not 0 < asset["bytes"] < 2**63
                    or sum(k in asset for k in ("url", "drive_id", "dropbox_path")) != 1):
                return {}
            items[key] = item, asset["bytes"]
        return items
    except (KeyError, TypeError, AttributeError, OSError, ValueError):
        return {}


def _queue(root, db, history, size):
    rows = [dict(r) for r in db.execute("""
        SELECT r.*, s.kind, s.status AS source_status, s.synced, s.manifest, s.manifest_status,
               g.process AS grant_process, g.training AS grant_training, j.id AS job,
               j.state AS job_state, j.attempts, j.checkpoint
        FROM recordings r JOIN sources s ON s.id=r.source_id
        LEFT JOIN grants g ON g.source_id=s.id LEFT JOIN jobs j ON j.recording=r.id
        ORDER BY r.external_id, r.id""")]
    locks = dict(db.execute("SELECT name,split FROM match_split"))
    old = {r["id"] for r in history["recordings"]}
    hashes = {r["reportedSha256"] for r in history["recordings"] if r["reportedSha256"]}
    short_ids = {key.split("_")[1] for key in old}
    groups = old | short_ids | {"plai-" + key for key in short_ids} | hashes
    # Resolve cross-source aliases transitively. An archived/done/active identity
    # remains excluded even when the same bytes appear under another VK ID.
    ids, digests = defaultdict(set), defaultdict(set)
    for r in rows:
        vid, sha = r["external_id"], r["sha"]
        if sha:
            ids[vid].add(sha)
            digests[sha].add((r["group_id"], r["split"]))
        if (r["state"] in ("live", "done") or r["job_state"] in ("running", "done", "failed", "revoked")
                or r["checkpoint"] or r["split"] == "test"):
            old.add(vid)
    old.update(k for k, values in ids.items() if len(values) > 1)
    hashes.update(k for k, values in digests.items() if len(values) > 1)
    while True:
        before = len(old), len(hashes), len(groups)
        for r in rows:
            if r["external_id"] in old or r["sha"] in hashes or r["group_id"] in groups:
                old.add(r["external_id"])
                if r["sha"]:
                    hashes.add(r["sha"])
                    groups.add(r["group_id"])
        if before == (len(old), len(hashes), len(groups)):
            break

    priority = {vid: n for n, vid in enumerate(history["priority"])}
    excluded, docs, selected = Counter(), {}, []
    for r in sorted(rows, key=lambda row: priority.get(row["external_id"], len(priority))):
        vid, sha, group = r["external_id"], r["sha"], r["group_id"]
        if r["kind"] != "vk" or not VK_ID.fullmatch(vid or ""):
            continue
        if vid in old or sha in hashes or group in groups:
            excluded["already_seen_or_conflicting"] += 1
            continue
        if (r["state"] != "queued" or r["job_state"] not in ("queued", "waiting")
                or r["attempts"] >= 3 or not r["synced"] or r["source_status"] not in ("ready", "metadata_only")
                or r["manifest_status"] != "ready" or not r["version"].isdigit()
                or not SHA.fullmatch(sha or "") or not r["asset"]):
            excluded["not_ready"] += 1
            continue
        if not all(r[k] == 1 for k in ("process", "training", "grant_process", "grant_training")):
            excluded["grant_required"] += 1
            continue
        keys = (f"g:{group}", f"s:{sha}", f"m:recording:{r['id']}", f"v:{r['source_id']}:{vid}")
        if (r["split"] not in ("train", "val") or not group or group == sha
                or group.lower() in ("unknown", "locked", "unassigned", "none", "pending")
                or any(locks.get(key) != r["split"] for key in keys)):
            excluded["group_or_split"] += 1
            continue
        alias = r["manifest"]
        if alias not in docs:
            docs[alias] = _manifest(root, alias)
        current = docs[alias].get((vid, r["version"]))
        if current is None:
            excluded["manifest_changed"] += 1
            continue
        item, length = current
        if (item.get("live") or item.get("locked") or item.get("sha256") != sha
                or item.get("asset") != r["asset"] or item.get("split") != r["split"]
                or item.get("group_id") != group or item.get("camera", "single") != r["camera"]
                or item["rights"].get("training") is not True
                or (r["public"] and item["rights"].get("public") is not True)):
            excluded["manifest_changed"] += 1
            continue
        old.add(vid)
        hashes.add(sha)
        selected.append(dict(id=vid, recording=r["id"], jobId=r["job"], version=r["version"],
                             sha256=sha, groupId=group, split=r["split"], bytes=length))
    return dict(status="planned", eligibleCount=len(selected), excluded=dict(excluded),
                batches=[selected[i:i+size] for i in range(0, len(selected), size)])


def backlog(root=None, batch_size=4):
    if type(batch_size) is not int or not 1 <= batch_size <= 1000:
        raise ValueError("batch size must be between 1 and 1000")
    history = archive()
    queue = dict(status="offline", eligibleCount=0, excluded={}, batches=[])
    if root is not None:
        root = Path(root)
        try:
            uri = (root / "state.sqlite").resolve(strict=True).as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as db:
                db.row_factory = sqlite3.Row
                db.execute("PRAGMA query_only=ON")
                db.execute("BEGIN")
                queue = _queue(root, db, history, batch_size)
        except (sqlite3.Error, OSError, TypeError, AttributeError, ValueError):
            queue["status"] = "unavailable"
    return dict(schema=1, readOnly=True, hashVerified=False, archive=history, queue=queue)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="existing worker root with state.sqlite and manifests/")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    try:
        print(json.dumps(backlog(args.root, args.batch_size), indent=2))
    except ValueError as error:
        parser.error(str(error))
