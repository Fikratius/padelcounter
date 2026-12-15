"""Post-inference comparison of ONE estimated game with an external score log.

The CSV clock is when an operator updated the display. Align in order using
only terminal times, never a team, score or predicted availability time.
"""
import argparse
import csv
import json
import math
from pathlib import Path

TEAMS = ('top', 'bottom')
MAX_LAG = 10


def score(value):
    games, points = value.split()
    return [int(n) for n in games.split(':')], points.split(':')


def full_game(events):
    """Verify start, continuity and exactly one finish under advantage rules."""
    if not events:
        return False
    initial = score(events[0]['score_before'])[0]
    state = (initial, ['0', '0'])
    counts = [0, 0]
    won = False
    for i, row in enumerate(events):
        if won or score(row['score_before']) != state:
            return False
        if i and (row['set'] != events[0]['set']
                  or int(row['event']) != int(events[i-1]['event']) + 1
                  or float(row['time_seconds']) <= float(events[i-1]['time_seconds'])):
            return False
        team = TEAMS.index(row['winner_team'])
        counts[team] += 1
        won = counts[team] >= 4 and counts[team] - counts[1-team] >= 2
        if won:
            games = initial.copy()
            games[team] += 1
            state = (games, ['0', '0'])
        elif min(counts) >= 3:
            state = (initial, ['AD' if n > min(counts) else '40' for n in counts])
        else:
            state = (initial, [('0', '15', '30', '40')[n] for n in counts])
        if score(row['score_after']) != state:
            return False
    return won


def align(rallies, events):
    """One-to-one, preserving input order. Unknown terminal times stay unmatched."""
    j = 0
    for i, rally in enumerate(rallies, 1):
        t = rally['t']
        if t is not None:
            while j < len(events) and float(events[j]['time_seconds']) < t:
                yield None, None, events[j]
                j += 1
            if j < len(events) and float(events[j]['time_seconds']) <= t + MAX_LAG:
                yield i, rally, events[j]
                j += 1
                continue
        yield i, rally, None
    for row in events[j:]:
        yield None, None, row


def compare(prediction, reference):
    start, end, near = (prediction[k] for k in ('start', 'end', 'nearTeam'))
    rallies = prediction['rallies']
    if not 0 <= start < end or near not in (0, 1):
        raise ValueError('invalid game window or team mapping')
    events = [row for row in reference if start <= float(row['time_seconds']) < end]
    initial = score(events[0]['score_before'])[0] if events else None
    previous = -math.inf
    for r in rallies:
        t, ready = r['t'], r['readyAt']
        if not (start <= r['start'] < end and previous < r['start']
                and (t is None or r['start'] <= t < end)
                and math.isfinite(ready) and ready >= (r['start'] if t is None else t)
                and r['winnerSide'] in (None, -1, 1) and isinstance(r['credited'], bool)):
            raise ValueError('invalid rally timing, side or credit')
        previous = r['start'] if t is None else t

    rows = []
    run = longest = 0
    for index, r, event in align(rallies, events):
        detail = dict(candidate=index, event=int(event['event']) if event else None,
                      matched=bool(r and event), correct=False, credited=bool(r and r['credited']))
        if r:
            t, side = r['t'], r['winnerSide']
            team = None if side is None else TEAMS[near if side == -1 else 1-near]
            detail.update(start=r['start'], t=t, readyAt=r['readyAt'], winner=team,
                          delaySeconds=None if t is None else round(r['readyAt']-t, 4),
                          displayPoints=r['displayPoints'], games=r['games'])
        if event:
            stamp = float(event['time_seconds'])
            games, points = score(event['score_after'])
            delta = [g-b for g, b in zip(games, initial)]
            detail.update(scoreUpdate=stamp, referenceWinner=event['winner_team'],
                          referencePoints=points, referenceGames=delta, referenceScore=event['score_after'])
        if r and event:
            winner_ok = None if team is None else team == event['winner_team']
            state_ok = r['displayPoints'] == points and r['games'] == delta
            detail.update(updateLagSeconds=round(stamp-t, 4), winnerCorrect=winner_ok,
                          stateCorrect=state_ok, correct=bool(r['credited'] and winner_ok and state_ok))
        run = run + 1 if detail['correct'] else 0
        longest = max(longest, run)
        rows.append(detail)

    full = full_game(events)
    delays = [d['delaySeconds'] for d in rows if d['matched'] and d['credited']]
    return dict(success=full and longest == len(events) == len(rows),
                fullReferenceGame=full, start=start, end=end, nearTeam=near, maxUpdateLagSeconds=MAX_LAG,
                referencePoints=len(events), candidates=len(rallies), credited=sum(d['credited'] for d in rows),
                matched=sum(d['matched'] for d in rows), correctStates=sum(d['correct'] for d in rows),
                longestCorrectRun=longest, missed=sum(d['candidate'] is None for d in rows),
                extra=sum(d['event'] is None for d in rows),
                wrongWinner=sum(d.get('winnerCorrect') is False for d in rows),
                unresolved=sum(r['winnerSide'] is None for r in rallies),
                missingCredits=sum(d['event'] is not None and not d['credited'] for d in rows),
                extraCredits=sum(d['event'] is None and d['credited'] for d in rows),
                maxDelaySeconds=max(delays, default=None), firstServeErrors=None, rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prediction', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with args.reference.open(encoding='utf-8-sig', newline='') as stream:
        result = compare(json.loads(args.prediction.read_text()), csv.DictReader(stream))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'rows'}))
