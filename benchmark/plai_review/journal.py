"""Post-seal, retrospective 219 diagnostic. No point labels or timestamps exported.

The caller must validate every forecast seal and the pinned source before
opening crops, then recheck them after review. All calibration neighborhoods
are retained here. This conditional analysis is separate from coverage.decode.
"""
from itertools import groupby

from . import audit, coverage, point_audit as point, referee

ZERO = ((), (0,0), ('0','0'))
MAX_ENUMERATED = 64


def _aggregate(states, graphic, docs):
    # Stable display intervals only. A missing column can provisionally stand
    # for love-all, but still needs an exact legal edge on the retained path.
    runs, cursor = [], 0
    for state, group in groupby(states):
        count = sum(1 for _ in group)
        if state is not None and count >= 3:
            runs.append((cursor,cursor+count-1,state))
        cursor += count
    values = [s if s[2] is not None else (*s[:2],('0','0')) for _,_,s in runs]
    starts = bool(runs and runs[0][0]==0 and values[0]==ZERO)
    result = dict(schema='plai-conditional-journal-v1',stableRuns=len(runs),
                  blankPointColumns=sum(s[2] is None for _,_,s in runs),
                  openingZeroCompatible=starts,terminalGraphicCompatible=bool(graphic),
                  includesAnchorFrames=True,ruleAssumed='golden',insertedPoints=0,
                  independentReference=False,referenceVerified=False,teamMappingVerified=False,
                  complete=False,scoreCertified=False,scoreEligible=False,developmentOnly=True)
    if not starts:
        return dict(result,optimalPaths=0,conditionalPoints=0,reports=[])

    # Longest directed path from the observed opening. Every edge earns one
    # point, regardless of elapsed time or how many observations were skipped.
    depth = [0]+[-1]*(len(runs)-1)
    ways = [1]+[0]*(len(runs)-1)
    parents = [[] for _ in runs]
    for j in range(1,len(runs)):
        for i in range(j):
            if depth[i]<0 or depth[i]+1<depth[j]:
                continue
            row = point._winner(values[i],values[j])
            if row is None:
                continue
            if depth[i]+1>depth[j]:
                depth[j],ways[j],parents[j] = depth[i]+1,0,[]
            ways[j] += ways[i]
            parents[j].append((i,row))

    # A shifted pair of final glyphs has no ordinary digit template. Count
    # only a separately flagged marker if one point closes both the tie and
    # match for the previous set's winner, immediately before that graphic.
    prior,games,points = values[-1]
    last = runs[-1][1]
    terminal = False
    if (graphic and depth[-1]==max(depth) and prior and games==(6,6) and runs[-1][2][2] is not None
            and len(states)-last>7 and all(s is None for s in states[last+1:])):
        candidates = [team for team in (0,1) if prior[team]==6 and
                      point.advance(((0,0),games,points),team,golden=True)[0][team]]
        if len(candidates)==1:
            terminal = True
            parents.append([(len(runs)-1,candidates[0])])
            depth.append(depth[-1]+1)
            ways.append(ways[-1])
    longest = max(depth)
    ends = [i for i,d in enumerate(depth) if d==longest]
    paths = sum(ways[j] for j in ends)
    observed = longest-int(terminal)
    backwards = [i for i in range(1,len(runs)) if point._winner(values[i],values[i-1]) is not None]
    blank = sum(runs[i][2][2] is None or runs[i-1][2][2] is None for i in backwards)
    result.update(optimalPaths=paths,ordinaryDisplaySteps=observed,
                  adjacentRollbacks=len(backwards)-blank,possibleRollbacksViaBlank=blank,
                  skippedStableRuns=len(runs)-observed-1,conditionalPoints=longest,
                  conditionalFinalStep=terminal,reachesLastDisplay=len(depth)-1 in ends,
                  unusableFromOpening=depth.count(-1))

    # Trace the whole optimal subgraph. Different paths can agree on a row
    # while disagreeing on the time assigned to that ordinal, or vice versa.
    times = [start/audit.HZ for start,_,_ in runs]+[(last+1)/audit.HZ]
    levels = []
    frontier = set(ends)
    for _ in range(longest):
        edges = [(i,j,row) for j in frontier for i,row in parents[j]]
        levels.append({(times[j],row) for i,j,row in edges})
        frontier = {i for i,_,_ in edges}
    levels.reverse()
    common = [dict(t=t,team=row) for level in levels if len(level)==1 for t,row in level]
    result.update(unanimousEvents=len(common),
                  ambiguousTimes=sum(len({t for t,_ in opts})>1 for opts in levels),
                  ambiguousRows=sum(len({row for _,row in opts})>1 for opts in levels),
                  allPathsCompared=paths<=MAX_ENUMERATED)

    # Forecasts enter only now. Never rank or choose paths based on agreement.
    def hypotheses():
        stack = [(j,[]) for j in ends]
        while stack:
            j,tail = stack.pop()
            if j==0:
                yield tail
            for i,row in parents[j]:
                stack.append((i,[dict(t=times[j],team=row),*tail]))

    reports = []
    for doc in docs:
        report = referee._compare(doc,common,[],[])
        for field in ('legacyNumeric','visualTimingOnly'):
            report.pop(field,None)
        if paths<=MAX_ENUMERATED:
            points = doc['points']
            stamp = [p['t'] for p in points]
            counters = []
            for events in hypotheses():
                matches = referee._pair(events,stamp)
                counts = dict(timeMatches=len(matches))
                if not doc.get('changeEnds',True):
                    cut = min(doc['cuts'],default=doc['duration']+1)
                    paired = [(events[i]['team'],points[j]['side']) for i,j in matches
                              if stamp[j]<cut and points[j]['side'] is not None]
                    direct = sum(row==int(side=='far') for row,side in paired)
                    counts.update(matchedSides=len(paired),nearTopAgree=direct,
                                  nearBottomAgree=len(paired)-direct)
                counters.append(counts)
            report['allPathRanges'] = {name:[min(c[name] for c in counters),
                                             max(c[name] for c in counters)] for name in counters[0]}
        reports.append(report)
    return dict(result,reports=reports)


def summary(frames,duration,docs):
    """Aggregate only. reports use unanimous positions, allPathRanges uses all paths."""
    docs = list(docs)
    if (not docs or abs(duration-audit.DURATION)>.01 or
            frames.shape!=(round(duration*audit.HZ),audit.H,audit.W) or frames.dtype!='uint8'):
        raise ValueError('expected sealed 219 forecasts and matching crops')
    for doc in docs:
        audit._validate(doc,'prediction')
        if (doc['videoSha256']!=referee.PINS[referee.TEST][0] or abs(duration-doc['duration'])>.01
                or doc.get('method') not in referee.METHODS or doc.get('overlayMasked') is not True
                or doc.get('wallMask')!=[.65,0,.35,.15] or doc.get('mask')!=[0,0,.35,.28]
                or doc.get('audioUsed') is not False or doc.get('referenceProvided') is not False):
            raise ValueError('expected masked video-only forecasts')
    cells,raw = coverage._cells(frames)
    states = [point._state([tuple(col) for col in row]) for row in cells]
    return _aggregate(states,coverage._finish(states,raw),docs)
