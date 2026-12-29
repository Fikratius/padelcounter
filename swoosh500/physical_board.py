"""Local, provisional scoreboard for score_capture(on_score=board).

Use one fresh path per recording. Open its file URL in a browser. The page
reloads locally and a heartbeat distinguishes a long rally from a dead writer.
"""

import os
import tempfile
import threading
import time
from copy import deepcopy
from pathlib import Path

from .plai_display import Display

_LABELS = {
    "waiting": "Ждём первое решение",
    "live": "Игра идёт",
    "pending": "Возможный матчбол. Наблюдение продолжается",
    "finished": "Запись завершена. Итог предварительный",
    "end_review": "Запись завершена. Итог матча не подтверждён",
    "empty": "Запись завершена без начислений",
    "stopped": "Наблюдение остановлено. Матч не завершён",
    "interrupted": "Связь прервана. Проверьте последнее очко",
    "conflict": "Расхождение в счёте. Начисления остановлены",
}
_ACTIVE = ("waiting", "live", "pending")


def _page(status, state):
    # Render only canonical values rebuilt by Display. No driver HTML,
    # exception strings, match identifiers or user-controlled names.
    rows = []
    for i, name in enumerate("AB"):
        values = (
            [state[k][i] for k in ("sets", "games", "points")] if state else ["—"] * 3
        )
        cells = "".join(f"<td>{n}</td>" for n in values)
        rows.append(f'<tr><th scope="row">Пара {name}</th>{cells}</tr>')
    footer = "Нет начислений"
    if state:
        who = "AB"[state["team"]]
        footer = f"Очко № {state['pointCount']} · Пара {who}"
        if state["setScores"]:
            footer += " · Сеты " + ", ".join(f"{a}–{b}" for a, b in state["setScores"])
    # Active pages reload until they receive a terminal state.
    heartbeat = refresh = ""
    if status in _ACTIVE:
        refresh = '<meta http-equiv="refresh" content="1">'
        heartbeat = f"""<script>
if(Date.now()-{int(time.time() * 1000)}>12000){{
 document.body.dataset.state='interrupted';
 document.getElementById('status').textContent='{_LABELS["interrupted"]}';
}}
</script>"""
    return f"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
{refresh}<title>Свуш · Счёт на корте</title>
<style>
*{{box-sizing:border-box}}body{{background:#071719;color:#e9f1ee;font-family:system-ui,sans-serif;
margin:0;min-height:100vh;display:grid;align-content:center;padding:3vmin;font-variant-numeric:tabular-nums}}
header,footer{{font-size:clamp(12px,3.6vmin,36px);color:#f6cc7a}}
table{{width:100%;table-layout:fixed;border-collapse:collapse;margin:2vmin 0}}
tr{{border-bottom:1px solid #456365}}th{{font-size:clamp(12px,4.4vmin,40px)}}
th:first-child{{text-align:left}}td{{font-size:clamp(30px,15vmin,150px);text-align:center;font-weight:750}}
tbody tr:first-child{{color:#d6ff86}}tbody tr:last-child{{color:#79e3ff}}
#status{{font-size:clamp(16px,4.6vmin,52px);margin:1vmin 0}}
[data-state="conflict"] #status,[data-state="interrupted"] #status{{color:#ff927a}}
</style></head><body data-state="{status}">
<header>СВУШ · Предварительный счёт · Не подтверждён</header>
<div id="status" role="status">{_LABELS[status]}</div>
<table aria-label="Счёт по парам"><thead><tr><th>Пара</th><th>Сеты</th><th>Геймы</th><th>Очки</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table><footer>{footer}</footer>{heartbeat}</body></html>"""


class CourtBoard:
    """One writer, one session. Always call finish(report) after capture."""

    def __init__(self, path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._display = Display()
        self._last = None
        self._status = None
        self._error = None

    def _publish(self, status, state):
        page = _page(status, state)
        with tempfile.NamedTemporaryFile(
            dir=self.path.parent, mode="w", encoding="utf8", delete=False
        ) as f:
            temp = Path(f.name)
            try:
                f.write(page)
                f.close()
                if self._status is None:
                    os.link(temp, self.path)
                else:
                    os.replace(temp, self.path)
            finally:
                temp.unlink(missing_ok=True)
        self._status = status

    def _pulse(self):
        while not self._stop.wait(3):
            with self._lock:
                if self._status not in _ACTIVE:
                    return
                try:
                    self._publish(self._status, self._last)
                except OSError as exc:
                    self._error = exc
                    return

    def __enter__(self):
        if self._status is not None:
            raise RuntimeError("Board already used")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._publish("waiting", None)
        self._worker = threading.Thread(target=self._pulse, daemon=True)
        self._worker.start()
        return self

    def _check(self):
        if self._error:
            raise self._error
        if self._status not in _ACTIVE or self._stop.is_set():
            raise RuntimeError("Board is not accepting decisions")

    def _conflict(self):
        self._publish("conflict", self._last)
        raise ValueError("Conflicting or out-of-order board update")

    def __call__(self, state):
        with self._lock:
            self._check()
            if (
                not isinstance(state, dict)
                or type(state.get("team")) is not int
                or state["team"] not in (0, 1)
                or type(state.get("pointCount")) is not int
                or state.get("awarded") is not True
                or state.get("scoreCertified") is not False
                or self._status == "pending"
            ):
                self._conflict()
            team = state["team"]
            near = team if state.get("side") == "near" else 1 - team
            trial = deepcopy(self._display)
            try:
                verified = trial.push(state["t"], state["side"], observed_near=near)
            except (ValueError, KeyError):
                self._conflict()
            terminal = verified["status"] == "finished"
            if terminal and state.get("status") == "finish_pending":
                verified["status"] = "finish_pending"
            # The caller can change ends immediately after a game.
            if any(state.get(k) != v for k, v in verified.items() if k != "nearTeam"):
                self._conflict()
            if terminal and state.get("nearTeam") is not None:
                self._conflict()
            if verified["status"] == "live":
                if type(state.get("nearTeam")) is not int or state["nearTeam"] not in (
                    0,
                    1,
                ):
                    self._conflict()
                verified["nearTeam"] = state["nearTeam"]
            self._publish(
                "pending" if terminal else "live", verified
            )
            self._display, self._last = trial, verified

    def finish(self, report):
        with self._lock:
            self._check()
            if (
                not isinstance(report, dict)
                or report.get("simulated") is not False
                or report.get("scoreCertified") is not False
                or report.get("unawarded", 0) != 0
                or report.get("lastScore") != (self._last or self._display.snapshot())
            ):
                self._conflict()
            self._publish(
                "empty"
                if not self._last
                else "end_review"
                if self._last["status"] == "finish_pending"
                else "finished"
                if self._status == "pending"
                else "stopped",
                self._last,
            )

    def __exit__(self, exc_type, exc, traceback):
        self._stop.set()
        self._worker.join()
        if self._status == "conflict":
            return
        if exc_type is not None:
            try:
                retracted = isinstance(exc, ValueError) and exc.args == (
                    "Later observations conflict with displayed score",
                )
                self._publish("conflict" if retracted else "interrupted", self._last)
            except OSError:
                # Preserve the acquisition error. A stale heartbeat still warns.
                pass
        elif self._error:
            raise self._error
        elif self._status in _ACTIVE:
            self._publish("interrupted", self._last)


def monitor(
    capture,
    assets,
    output,
    screen,
    *,
    watch_ends=None,
    fixed_ends=False,
    temporal_depth=False,
):
    """Send verified snapshots from a live capture or a registered recording."""
    from .physical_vision import score_capture

    output, screen = Path(output), Path(screen)
    if screen.resolve().is_relative_to(output.resolve()):
        raise ValueError("Keep the screen outside the final report")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if fixed_ends and watch_ends:
        raise ValueError("Choose one end-change policy")
    with CourtBoard(screen) as board:
        report = score_capture(
            capture,
            Path(assets),
            output,
            watch_ends=watch_ends,
            fixed_ends=fixed_ends,
            temporal_depth=temporal_depth,
            on_score=board,
        )
        board.finish(report)
    return report


if __name__ == "__main__":
    import argparse
    import json

    from .physical_stream import open_capture

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("recording", type=Path)
    cli.add_argument("--assets", type=Path, required=True)
    cli.add_argument("--screen", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    ends = cli.add_mutually_exclusive_group()
    ends.add_argument("--fixed-ends", action="store_true")
    ends.add_argument("--watch-ends", action="store_true", default=None)
    ends.add_argument("--rule-ends", action="store_false", dest="watch_ends", default=None)
    cli.add_argument("--temporal-depth", action="store_true")
    args = vars(cli.parse_args())
    root = args.pop("recording")
    if any(
        args[k].resolve().is_relative_to(root.resolve()) for k in ("output", "screen")
    ):
        cli.error("Keep the reports and board outside the recording")
    print(json.dumps(monitor(open_capture(root), **args), indent=2))
