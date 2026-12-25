"""Offline audit of archived score references. Never supplies input to a referee."""
import csv
import hashlib
import json
import math
import re
from pathlib import Path

BENCH = Path(__file__).resolve().parent
VISION = BENCH / 'source_vision'
RESULTS = VISION / 'results'
PLAI = BENCH.parent / 'research/plai-cloud-dec24'
REFERENCE = RESULTS / 'integration-audit-20261216/reference'
ZERO = '0:0 0:0'


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def table(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def advance(state, side):
    """One legal increment under the advantage format used by this archive."""
    games, points = state.split()
    games = list(map(int, games.split(':')))
    points = points.split(':')
    if len(games) != 2 or min(games) < 0 or len(points) != 2 or side not in (0, 1):
        raise ValueError('invalid score')
    other = 1 - side
    if 'AD' in points and sorted(points) != ['40', 'AD']:
        raise ValueError('invalid advantage')
    steps = ['0', '15', '30', '40', 'AD']
    a, b = (steps.index(p) for p in points)
    if side:
        a, b = b, a
    if a == 4 or (a == 3 and b < 3):
        games[side] += 1
        points = ['0', '0']
    elif b == 4:
        points[other] = '40'
    else:
        points[side] = steps[a+1]
    return ':'.join(map(str, games)) + ' ' + ':'.join(points)


def set_done(state):
    games, points = state.split()
    a, b = map(int, games.split(':'))
    return points == '0:0' and max(a, b) == 6 and min(a, b) <= 4


def audit_events(rows, corrections):
    """Never insert a point for a correction. Preserve the original broken links."""
    previous, current, last_time, in_set = ZERO, 1, -1, 0
    games, breaks, finals = [], [], []
    active = None
    used = 0
    for index, row in enumerate(rows, 1):
        number = int(row['set'])
        t = float(row['time_seconds'])
        if not math.isfinite(t) or t < 0 or t <= last_time or int(row['event']) != index:
            raise ValueError('bad event clock or sequence')
        if current != number:
            if number != current+1 or active or not set_done(previous):
                raise ValueError('bad set boundary')
            finals.append(previous.split()[0])
            previous, current, in_set = ZERO, number, 0
        if set_done(previous):
            raise ValueError('event after completed set')
        in_set += 1
        if int(row['point_in_set']) != in_set:
            raise ValueError('bad point index')
        before, after = row['score_before'], row['score_after']
        side = ['top', 'bottom'].index(row['winner_team'])
        if advance(before, side) != after:
            raise ValueError(f'illegal point transition at {index}')
        if active is None:
            if not before.endswith(' 0:0'):
                raise ValueError('game lacks initial state')
            game_in_set = 1 + sum(map(int, before.split()[0].split(':')))
            active = dict(game=f'{current}.{game_in_set}', first=index, start=t, clean=True)
        changes = [c for c in corrections if last_time < float(c['time_seconds']) < t]
        if previous != before or changes:
            cursor, chain, correction_time = previous, [], last_time
            for change in changes:
                when = float(change['time_seconds'])
                if (int(change['set']) != current or when <= correction_time or
                        cursor != change['previous_state']):
                    raise ValueError('inconsistent correction chain')
                correction_time = when
                cursor = change['corrected_state']
                chain.append([when, cursor])
            used += len(changes)
            active['clean'] = False
            breaks.append(dict(game=active['game'], between=[index-1, index],
                               after=previous, before=before, corrections=chain,
                               documented=bool(chain) and cursor == before))
        previous, last_time = after, t
        if after.endswith(' 0:0'):
            games.append(dict(**active, last=index, end=t))
            active = None
    if active or not set_done(previous) or used != len(corrections):
        raise ValueError('incomplete final set or unattached correction')
    finals.append(previous.split()[0])
    clean = [g for g in games if g['clean']]
    return dict(records=len(rows), games=len(games), sets=finals, breaks=breaks,
                continuousGames=len(clean),
                continuousGameRecords=sum(g['last']-g['first']+1 for g in clean),
                excludedEvents=[[g['first'], g['last']] for g in games if not g['clean']],
                developmentReplay=next((g for g in clean if g['game'] == '2.8'), None))


def pari():
    path = REFERENCE / 'score_events.csv'
    summary = audit_events(table(path), table(REFERENCE / 'score_corrections.csv'))
    final = load(RESULTS / 'pari-rig-20261216/reference-score.json')
    scores = [f'{x}:{y}' for x, y in zip(*(team['sets'] for team in final['teams']))]
    replay = BENCH / 'twin/results/continuity-28'
    verified = {}
    for line in (replay / 'replay.sha256').read_text().splitlines():
        digest, name = line.split()
        verified[name] = digest == hashlib.sha256((replay / name).read_bytes()).hexdigest()
    check = load(replay / 'game28.refined.check.json')
    game = summary['developmentReplay']
    if game:
        game.update(replayWindow=[check['start'], check['end']],
                    eventIDsAgree=[r['event'] for r in check['rows']] ==
                    list(range(game['first'], game['last']+1)),
                    clock=check['referenceClock'], contactTimingVerified=check['contactTimingVerified'])
    return dict(**summary, finalDisplayAgrees=scores == summary['sets'],
                sameCSVAsRig=path.read_bytes() == (RESULTS / 'rig-pari-20261218/score_events.csv').read_bytes(),
                archivedReplayHashes=verified, replayFolder=str(replay.relative_to(BENCH)),
                blockers=['corrected_games', 'display_times_only', 'development_replay'])


def ocr_state(state):
    return ' '.join(':'.join(map(str, part)) for part in state)


def ocr_errors(events):
    broken = []
    for i, point in enumerate(events):
        if (not math.isfinite(point['t']) or point['t'] < 0 or
                (i and (events[i-1]['after'] != point['before'] or
                        events[i-1]['t'] >= point['t'])) or
                advance(ocr_state(point['before']), point['winner_team']) != ocr_state(point['after'])):
            broken.append(i+1)
    return broken


def plai():
    base = PLAI / 'scoreboard-full'
    full = load(base / 'ledger.json')
    runs = load(base / 'state-runs.json')['runs']
    variants = {}
    for name in ('full', 'ten', 'dense', 'discovery', 'five', 'template'):
        data = load(PLAI / ('scoreboard-'+name) /
                    ('ledger.json' if name in ('full', 'ten') else 'review.json'))
        events = data['events']
        variants[name] = dict(events=len(events), samples=data['samples'], decoded=data['decoded'],
                              invalid=ocr_errors(events), review=len(data['review']),
                              sameEventsAsFull=events == full['events'],
                              verified=data['referenceVerified'], complete=data['complete'])
    return dict(variants=variants, firstBefore=ocr_state(full['events'][0]['before']),
                transitionTimes=[e['t'] for e in full['events']], lastStateRun=runs[-1],
                sourceIdentityVerified=full['sourceIdentityVerified'],
                format219Verified=load(PLAI / 'scoreboard-219/dense-format.json')['formatVerified'],
                cellsOnly={name:len(load(PLAI / ('scoreboard-'+name) / 'cells.json')['rows'])
                           for name in ('second', 'transition')},
                screeningVideos=len(load(PLAI / 'scoreboard-screen/screen.json')),
                blockers=['nonzero_first_display', 'long_unchanged_display', 'unverified_teams_and_events'])


def padelvic():
    inventory = load(VISION / 'reference_inventory.json')
    review = load(VISION / 'independent_reference_review.json')
    partial = load(BENCH / 'panasonic-reference.partial.json')
    rows = inventory['rows']
    sides = {r['id']:(r['outcome']['terminalTime'], r['outcome']['winnerSide'])
             for r in rows if r['outcome']}
    checks = {p['clipId']:(p['t'], p['winnerSide']) for p in partial['points']}
    return dict(intervals=len(rows), historicalSides=len(sides),
                duplicateSideList=checks == sides and len(partial['points']) == len(sides),
                uncoveredTailSeconds=round(inventory['durationSeconds'] - rows[-1]['end'], 2),
                reviewedBlocks=sum(b['reviewed'] for b in review['blocks']),
                totalBlocks=len(review['blocks']), independentPoints=len(review['points']),
                teamIdentityVerified=review['teamIdentityVerified'],
                blockers=['partial_side_labels', 'unverified_teams', 'incomplete_match'])


def barcelona():
    runtime = (BENCH.parent / 'src/blocks/01-runtime.js').read_text(encoding='utf8')
    block = re.search(r'const actualFinal=\{(.*?)\n\};', runtime, re.S).group(1)
    sets = json.loads(re.search(r'sets:(\[\[.*?\]\])', block).group(1))
    data = load(BENCH / 'padeltracker-v2-inventory-results.json')
    return dict(womensFinalSets=sets, pointJournalAbsent='pointByPoint:null' in block,
                imageLabels=data['totalImages'], multiBallFrames=data['multiBallFrames'],
                blockers=['final_sets_only', 'tracking_labels_not_point_events'])


def report():
    return dict(schema='reference-integrity-v1', refereeInputAllowed=False, scoreCertified=False,
                pari=pari(), plai=plai(), padelvic=padelvic(), barcelona=barcelona())


if __name__ == '__main__':
    print(json.dumps(report(), ensure_ascii=False, indent=2, allow_nan=False))
