"""Read-only listings of the archived PLAI sources via the configured provider CLIs.

Run python3 -m swoosh500.plai_inventory. Names alone never verify bytes, a
particular kernel version, rights, or readiness for training. No file transfers.
"""
import csv
import io
import json
import re
import subprocess


# Match directories from research/plai-cloud-dec24/{kaggle,extended-learning}
# extraction scripts. Only the new pilot uses a literal 'pilot' directory.
EXPORTS = {
    "swoosh-plai-twin-new-pilot": ("456242152",),
    "swoosh-plai-twin-six": ("456242208", "456242219", "456242232",
                             "456242234", "456242455", "456242681"),
    "swoosh-plai-twin-three": ("456242154", "456242164", "456242190"),
    "swoosh-learning-ten-minute-pilot": ("456242154",),
    "swoosh-learning-extended-two": ("456242164", "456242208"),
}
TEN = tuple(mid for slug, ids in EXPORTS.items() if "plai-twin" in slug for mid in ids)
PROBE = "456242150"  # CLOUD_MEDIA_PILOT.md V5 and kaggle/plai-twin/run.py
VOLUME = "swoosh-results:/shadow-audit"
KERNELS = {
    "swoosh-plai-ten-v3": ("inventory.json",),
    "swoosh-cloud-probe": (),
    "swoosh-plai-pose": ("pose.json",),
    **{slug: (() if slug.endswith("new-pilot") else ("batch.json",)) for slug in EXPORTS},
    **{slug: ("shadow-ball.pt", "comparison.json") for slug in
       ("swoosh-twin-shadow-ten", "swoosh-shadow-extended", "swoosh-shadow-v3")},
}
MODAL_FILES = ("456242234.npz", "456242455.npz", "v3-shadow-ball.pt")
MODAL_OTHER = ("456242234-hard.npz", "456242455-hard.npz", "shadow-ball.pt",
               "v2-shadow-ball.pt", "ten-ball.pt", "manifest.json", "candidates.npz")
PAIR = ("candidates.npz", "manifest.json")
PAGE_SIZE = 200
MAX_PAGES = 20
ANSI = re.compile(r"\x1b\[[0-9;]*m")
NEXT = re.compile(r"^\s*next[ _-]*page[ _-]*token\s*[:=]\s*([A-Za-z0-9._~+/%=-]{1,4096})\s*$", re.I)
TRUNCATED = re.compile(r"truncated|\.\.\.|…|more results|--page-token|next[ _-]*page", re.I)


def _run(args):
    """Keep diagnostics private, including page tokens, account details and paths."""
    try:
        p = subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True,
                           encoding="utf-8", errors="replace", timeout=30, check=False)
    except FileNotFoundError:
        return "cli_missing", "", ""
    except (OSError, subprocess.TimeoutExpired):
        return "unknown", "", ""
    out, err = ANSI.sub("", p.stdout), ANSI.sub("", p.stderr)
    if p.returncode or err:
        reason = (out if p.returncode else "") + "\n" + err
        if re.search(r"\b40[13]\b|unauthori[sz]ed|forbidden|permission denied|"
                     r"not authenticated|kaggle\.json|credentials|token (?:missing|not found)|"
                     r"auth(?:entication)? (?:required|failed)|please (?:log|sign) in", reason, re.I):
            return "auth_required", "", ""
        if re.search(r"\b404\b|(?:kernel|volume|path|notebook).*?(?:not found|does not exist)", reason, re.I):
            return "not_found", "", ""
        if p.returncode:
            return "unknown", "", ""
    return "ok", out, err


def _csv_page(out, err):
    # Kaggle versions can print the continuation token before or after CSV,
    # on either stream. A broken token must not silently end the listing.
    lines, tokens = [], []
    clipped = False
    for stdout, stream in ((True, out), (False, err)):
        for line in stream.splitlines():
            if not line.strip():
                continue
            token = NEXT.fullmatch(line)
            if token:
                tokens.append(token[1])
            elif TRUNCATED.search(line):
                clipped = True
            elif stdout and not line.startswith(("Warning: Your Kaggle API key",
                                                 "Warning: Looks like you")):
                lines.append(line)
    if not lines:
        return [], None, "truncated" if tokens or clipped else "unknown"
    rows = csv.reader(io.StringIO("\n".join(lines)), strict=True)
    try:
        header = [re.sub("[ _-]", "", s.strip().lstrip("\ufeff").lower()) for s in next(rows)]
        cols = [i for i, key in enumerate(header) if key in ("name", "filename", "path", "filepath")]
        if len(cols) != 1:
            return [], None, "unknown"
        paths = []
        for row in rows:
            if len(row) != len(header) or not row[cols[0]]:
                return paths, None, "unknown"
            name = row[cols[0]].removeprefix("./").removeprefix("/kaggle/working/")
            if not name or "\n" in name or "\ufffd" in name:
                return paths, None, "unknown"
            paths.append(name)
    except (csv.Error, StopIteration):
        return [], None, "unknown"
    if clipped or len(set(tokens)) > 1 or (len(paths) >= PAGE_SIZE and not tokens):
        return paths, None, "truncated"
    return paths, tokens[0] if tokens else None, "listed"


def _kaggle(slug):
    base = ["kaggle", "kernels", "files", "filippgezalov/" + slug, "--csv",
            "--page-size", str(PAGE_SIZE)]
    paths, seen, args = set(), set(), base
    for _ in range(MAX_PAGES):
        status, out, err = _run(args)
        if status != "ok":
            return status, paths
        page, token, status = _csv_page(out, err)
        if paths.intersection(page) or token in seen:
            return "truncated", paths
        paths.update(page)
        if not token:
            return status, paths
        seen.add(token)
        args = base + ["--page-token", token]
    return "truncated", paths


def _modal():
    status, out, err = _run(["modal", "volume", "ls", "swoosh-results", "/shadow-audit"])
    if status != "ok":
        return status, set()
    # Modal's plain and Rich listings both put the path first. Do not
    # let a clipped name or an unrecognised layout establish absence.
    paths, table = set(), False
    short_columns = False
    clipped = bool(TRUNCATED.search(out + "\n" + err))
    for line in out.splitlines():
        line = line.strip()
        if not line or line[0] in "╭╰┏┗┡└┌├┠╞─━+" or TRUNCATED.search(line):
            continue
        if re.match(r"^(path|name|filename)\s+type\s+", line, re.I):
            table = short_columns = True
            continue
        if short_columns:
            fields = line.split(None, 2)
        else:
            fields = [s.strip() for s in re.split(r"[┃│|]|\s{2,}", line) if s.strip()]
        if not fields:
            continue
        if fields[0].lower() in ("path", "name", "filename"):
            table = True
            continue
        if table and len(fields) > 1 and fields[1].lower() in ("dir", "directory", "symlink"):
            continue
        name = fields[0]
        if not table and (len(fields) > 1 or re.search(r"\s", name)):
            return "unknown", paths
        if name.startswith(("/shadow-audit/", "shadow-audit/")):
            name = name.split("shadow-audit/", 1)[1]
        if name.startswith("/") or "\ufffd" in name:
            return "unknown", paths
        if "/" not in name and name and name not in (".", ".."):
            paths.add(name)
    if clipped:
        return "truncated", paths
    return ("listed" if table or paths else "unknown"), paths


def _report(slug, required, status, paths):
    """Only emit names from static allowlists. Pair exports within one directory."""
    full = status == "listed"
    files = set(required).intersection(paths)
    matches = {}
    if slug == VOLUME:
        files.update(set(MODAL_OTHER).intersection(paths))
    for mid in EXPORTS.get(slug, ()):
        folder = "pilot" if slug.endswith("new-pilot") else mid
        found = [name for name in PAIR if f"{folder}/pseudo/{name}" in paths]
        matches[mid] = _match(found, sorted(set(PAIR) - set(found)), full)
        files.update(found)
    if slug in ("swoosh-plai-ten-v3", "swoosh-cloud-probe"):
        for mid in TEN if slug.endswith("ten-v3") else (PROBE,):
            aliases = (f"-227334855_{mid}.mp4", f"video-227334855_{mid}.mp4", f"{mid}.mp4")
            if mid == PROBE:
                aliases += ("pari.mp4",)
            found = sorted(set(aliases).intersection(paths))
            matches[mid] = _match(found, [] if found else [aliases[0]], full)
            files.update(found)
    return dict(provider="modal" if slug == VOLUME else "kaggle", status=status,
                files=sorted(files), missing=sorted(set(required) - files) if full else None,
                matches=matches)


def _match(found, missing, full):
    state = "present" if not missing else ("incomplete" if found else "absent")
    return dict(files=found, missing=missing if full else None, status=state if full else "unknown")


def inventory():
    """Return a JSON-safe snapshot. 'listed' only describes listing completeness."""
    sources = {slug: _report(slug, names, *_kaggle(slug)) for slug, names in KERNELS.items()}
    sources[VOLUME] = _report(VOLUME, MODAL_FILES, *_modal())
    return dict(schema=1, readOnly=True, hashVerified=False, sources=sources)


if __name__ == "__main__":
    print(json.dumps(inventory(), indent=2, sort_keys=True))
