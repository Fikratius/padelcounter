"""Build a local four-camera replay AFTER sealing the decisions and review.

This module is deliberately outside the referee. It consumes both pins, never
changes the score and works without any source pixels or network connection.
"""

import argparse
import json
from collections import Counter
from html import escape
from pathlib import Path

from .plai_rig_eval import NON_POINTS, TOLERANCE, _checked, _unique_links
from .plai_score_view import embed, render
from .plai_transfer_audit import audit
from .swoosh import checked

TITLES = {
    "correct": "Верно",
    "wrong": "Ошибка",
    "miss": "Пропуск",
    "ambiguous": "Спорное время",
    "unawarded": "После финиша",
    "feed": "Передача мяча",
    "first_fault": "Первая ошибка подачи",
    "let": "Переигровка",
    "unknown": "Нет разметки исхода",
    "extra": "Без пары по времени",
}

CSS = """
.review{margin:16px 0;padding:clamp(13px,3vw,28px)}
.review h2{font-size:clamp(18px,3vw,26px);letter-spacing:-.03em}
.review p{margin:8px 0;color:#c8d5d6;font-size:14px}
.review .stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(126px,1fr));gap:8px;margin:18px 0}
.stats div{background:#0b171a;border-radius:14px;padding:12px}
.stats strong{display:block;font-size:26px;line-height:1.25;color:var(--a)}
.stats div:nth-child(2) strong,.stats div:nth-child(3) strong{color:var(--amber)}
.review .row{flex-wrap:wrap}
.review table{width:100%;border-collapse:collapse;text-align:left;white-space:nowrap;font-size:14px}
.review th,.review td{padding:10px;border-bottom:1px solid var(--line)}
.review th{background:#1b2c31;position:sticky;top:0}
.review td:last-child{white-space:normal;min-width:160px}
.review button{color:var(--b);font-weight:600;padding:0 12px}
.review tr[data-tag=correct] td:last-child{color:var(--a)}
.review tr:not([data-tag=correct]) td:last-child{color:var(--amber)}
.review .box{overflow:auto;max-height:62vh;margin-top:14px}
"""
JS = """
$('statusFilter').onchange=ev=>{
 const kind=ev.target.value;
 document.querySelectorAll('tr[data-tag]').forEach(el=>el.hidden=!!kind&&el.dataset.tag!==kind);
};
document.querySelectorAll('button[data-t]').forEach(el=>el.onclick=()=>{
 jump(Number(el.dataset.t)-5);
 $('replay').scrollIntoView({block:'start'});
 toggle(true);
});
"""


def _verdict(q, teams):
    if q["confidence"] == "low" or q["kind"] != "point" or q["side"] is None:
        return None
    return q["team"] if teams else q["side"]


def comparison(report, window):
    """Reproduce the two reciprocal assignments and retain surplus calls."""
    labels = window["labels"]
    teams = report["teamAwards"] is not None
    calls = sorted(
        report["unmatchedCalls"] + [r["call"] for r in report["rows"] if r["call"]],
        key=lambda e: e["t"],
    )
    paid = [q for q in calls if q["awarded"]]
    links = _unique_links(labels, paid, TOLERANCE)
    known = {r["t"]: r for r in report["rows"]}
    rows = []
    for i, label in enumerate(labels):
        j = links.get(i)
        actual = _verdict(label, teams)
        if actual is None and j is None:
            continue
        if j is None:
            stage = known[label["t"]]["awardedStage"]
            tag = stage if stage in ("unawarded", "ambiguous") else "miss"
            predicted = None
        else:
            call = paid[j]
            predicted = call["team" if teams else "side"]
            if actual is None:
                kind = label["kind"]
                tag = (
                    kind
                    if kind in NON_POINTS and label["confidence"] != "low"
                    else "unknown"
                )
            else:
                tag = "correct" if predicted == actual else "wrong"
        rows.append((label["t"], tag, actual, predicted))
    used = set(links.values())
    for j, call in enumerate(paid):
        if j not in used:
            rows.append((call["t"], "extra", None, call["team" if teams else "side"]))
    return sorted(rows, key=lambda r: r[0])


def _pair(pair):
    return "–".join(map(str, pair))


def _score(s):
    if not s:
        return "0–0"
    parts = list(map(_pair, s["setScores"]))
    if s["status"] not in (
        "finished",
        "contradiction",
        "finish_pending",
        "finish_disputed",
    ):
        parts += [_pair(s["games"]), _pair(s["points"])]
    return " · ".join(parts)


def review_html(run, reference, forecast, review, title, movie=None):
    report = audit(run, reference, forecast, review)
    obj = json.loads(_checked(reference, review))
    window = obj.get("all", obj)
    rows = comparison(report, window)
    meta = json.loads((run / "summary.json").read_bytes())
    page = render(
        checked(run / "events.jsonl", forecast),
        checked(run / "phases.jsonl", meta["phaseSha256"]),
        checked(run / "score.jsonl", report["scoreSha256"]),
        meta["start"],
        meta["end"],
        meta["changeEnds"],
        swaps=meta.get("observedEndChanges"),
        provisional_end=meta.get("provisionalEnd", False),
    )
    if movie is not None:
        page = embed(page, movie.read_bytes())
    teams = report["teamAwards"] is not None
    m = report["teamAwards"] or report["awarded"]
    counts = Counter(tag for _, tag, _, _ in rows)
    if counts["correct"] != m["correct"] or counts["wrong"] != m["wrong"]:
        raise ValueError("Comparison disagrees with audit")
    metrics = [
        (
            f"{m['correct']} / {m['known']}",
            "верно по парам" if teams else "верно по сторонам",
        ),
        (m["wrong"], "неверно по парам" if teams else "неверно по сторонам"),
        (m["missedOrAmbiguous"], "без точного решения"),
        (m["callsWithoutUniqueKnownPoint"], "без привязки к очку"),
        (m["longestTimedRun"], "верно подряд"),
    ]
    stats = "".join(
        f"<div><strong>{a}</strong><small>{b}</small></div>" for a, b in metrics
    )
    baseline = "Разметка по видео. Счёт пар за весь матч не подтверждён."
    if teams and window.get("synthetic") and window.get("sets"):
        baseline = "Сценарий симуляции · " + " · ".join(map(_pair, window["sets"]))
    head = f"""<section class="panel review"><h2>{escape(title)}</h2>
    <div class="stats">{stats}</div><b>Свуш к концу записи · {escape(_score(meta["lastScore"]))}</b>
    <p>{escape(baseline)}</p>
    <p>Сверка после расчёта. Допуск ±{TOLERANCE:g} с. Правильный ответ требует единственного совпадения в обе стороны.
    Неопределённые эпизоды ({m["unresolvedBarriers"]}) прерывают серию. Начисления без привязки могут включать спорные эпизоды.</p></section>"""
    options = "".join(
        f'<option value="{tag}">{text} ({counts[tag]})</option>'
        for tag, text in TITLES.items()
        if counts[tag]
    )
    labels = {None: "—", "near": "Ближняя", "far": "Дальняя", 0: "Пара А", 1: "Пара B"}
    parts = []
    for t, tag, actual, predicted in rows:
        ticks = round(t * 10)
        when = f"{ticks // 600:02d}:{ticks // 10 % 60:02d},{ticks % 10}"
        parts.append(
            f'<tr data-tag="{tag}"><td><button data-t="{t}">{when}</button></td>'
            f"<td>{labels[actual]}</td><td>{labels[predicted]}</td><td>{TITLES[tag]}</td></tr>"
        )
    table = f"""<section class="panel review"><div class="row"><h2>Сверка по эпизодам</h2>
    <select id="statusFilter" aria-label="Фильтр решений"><option value="">Все эпизоды</option>{options}</select></div>
    <p>Нажмите время, чтобы начать повтор за пять секунд до события. Время отсчитывается от начала записи.
    Прочерк означает отсутствие однозначного победителя в этой колонке.</p>
    <div class="box"><table><thead><tr><th>Время</th><th>Проверка</th><th>Свуш</th><th>Результат</th></tr></thead>
    <tbody>{"".join(parts)}</tbody></table></div></section>"""
    return (
        page.replace("</style>", CSS + "</style>", 1)
        .replace('<div class="grid">', head + '<div class="grid" id="replay">', 1)
        .replace("<footer>", table + "<footer>", 1)
        .replace("jump(start);\n</script>", JS + "jump(start);\n</script>", 1)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("forecast")
    parser.add_argument("review")
    parser.add_argument("output", type=Path)
    parser.add_argument("--title", default="Свуш · Сверка решений")
    parser.add_argument(
        "--movie", type=Path, help="Optional silent synchronized quartet mosaic"
    )
    args = vars(parser.parse_args())
    dest = args.pop("output")
    html = review_html(**args)
    with dest.open("x", encoding="utf-8") as out:
        out.write(html)
