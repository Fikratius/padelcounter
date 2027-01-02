"""Append public PLAI channel IDs to an exhausted blind queue, preserving order."""

import html
import json
import re
from http.cookiejar import CookieJar
from pathlib import Path
from urllib.request import HTTPCookieProcessor, build_opener

from .plai_unseen_review import candidates

CHANNEL = "https://vkvideo.ru/@plai.sport"
LISTINGS = (CHANNEL, CHANNEL + "/all", "https://vk.com/video/@plai.sport")


def extend(catalog, page):
    """Keep only video identifiers from the original owner. Never retain URLs."""
    text = html.unescape(page)
    ids = set(re.findall(r'(?:video|video_id["\s:=]+)(-227334855_\d{9})(?!\d)', text))
    return [*catalog, *sorted(ids.difference(catalog), reverse=True)]


def refresh(catalog, root, after, seen):
    """Use only the channel listing. Freeze the expanded pool before screening."""
    if candidates(catalog, after, seen):
        raise ValueError("Current queue still has unexamined recordings")
    # The channel may set anonymous redirect cookies. Keep these in memory
    # only during discovery. Never forward them to the downloader or logs.
    client = build_opener(HTTPCookieProcessor(CookieJar()))
    updated = catalog
    attempts = []
    for listing in LISTINGS:
        try:
            with client.open(listing, timeout=30) as response:
                page = response.read(12_000_000).decode("utf-8", errors="replace")
        except OSError as exc:
            attempts.append(type(exc).__name__)
            if getattr(exc, "code", None) in {401, 403, 429}:
                break
            continue
        updated = extend(catalog, page)
        attempts.append(len(updated) - len(catalog))
        if len(updated) > len(catalog):
            break
    snapshot(root, updated, after, seen, attempts)
    print("New public recordings", len(updated) - len(catalog), flush=True)
    return updated


def snapshot(root, updated, after, seen, attempts):
    receipt = {
        "catalog": updated,
        "listingResults": attempts,
        "after": after,
        "seen": seen,
        "order": candidates(updated, after, seen),
    }
    with (Path(root) / "queue.json").open("x") as f:
        json.dump(receipt, f)


def run(root, after, seen, catalog, *, window_seconds):
    from .plai_unseen_review import run as sample

    if candidates(catalog, after, seen):
        updated = catalog
        snapshot(root, catalog, after, seen, [])
    else:
        updated = refresh(catalog, root, after, seen)
    sample(root, after, seen, updated, window_seconds=window_seconds)


def pinned_queue(path, original, info):
    """Check the persisted ID list before treating its first match as unseen."""
    queue = json.loads(path.read_bytes())
    catalog = queue["catalog"]
    after, seen = info["after"], info["seen"]
    if (
        catalog[: len(original)] != original
        or len(set(catalog)) != len(catalog)
        or [i for i in catalog[len(original) :] if i not in {after, *seen}]
        != sorted(set(catalog[len(original) :]) - {after, *seen}, reverse=True)
        or not set(original[14:]).issubset({after, *seen})
        or queue["after"] != after
        or queue["seen"] != seen
        or queue["order"] != candidates(catalog, after, seen)
        or queue["order"] != info["order"]
    ):
        raise ValueError("Refresh queue does not match the intake")
    return catalog


def advance(queue_file, receipt_file, original):
    """Advance exactly through attempted IDs, including unavailable recordings."""
    info = json.loads(receipt_file.read_bytes())
    catalog = pinned_queue(queue_file, original, info)
    rows = info["attempts"]
    tried = [a["source"] for a in rows]
    if (
        tried != info["order"][: len(tried)]
        or (not tried and info["order"])
        or any(
            a["status"] not in {"duration", "unavailable", "invalid_media"}
            for a in rows[:-1]
        )
        or bool(info["downloaded"]) != bool(rows and rows[-1]["status"] == "sampled")
        or (info["downloaded"] and info["source"] != tried[-1])
        or (
            rows
            and rows[-1]["status"]
            not in {"duration", "unavailable", "invalid_media", "sampled"}
        )
    ):
        raise ValueError("Inconsistent attempts for queue continuation")
    cursor = [info["after"], *tried]
    return (cursor[-1], [*info["seen"], *cursor[:-1]]), catalog


if __name__ == "__main__":
    import argparse

    from .plai_intake_probe import notebook

    cli = argparse.ArgumentParser(description="Continue a saved private PLAI queue")
    cli.add_argument("queue", type=Path)
    cli.add_argument("receipt", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    duration = json.loads(args.receipt.read_bytes())["windowSeconds"]
    book = notebook(resume=(args.queue, args.receipt), review_seconds=duration)
    with args.output.open("x") as stream:
        json.dump(book, stream)
