"""Select a provisional start mode using only the quartet startup packets.

A clip can start mid-rally before the player tracker has initialised.
If sustained bearings from both halves precede the first player observation,
stay in ball-only mode. Otherwise keep the formation and serve checks.
Latch once. Neither route gets the simulation, broadcast or match review.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from . import plai_rig_exchange, plai_rig_flight


def startup(rows, fps):
    counts = Counter()
    for row in rows:
        if any(p['observed'] for p in row.get('players',{}).get('players',[])):
            return 'exchange',row['readyAt']
        sides = {r['side'] for r in row['candidates']}
        if len(sides)==1:
            counts.update(sides)
        # At least a fifth of a second of observed frames per half.
        if min(counts[-1],counts[1])*5 >= fps:
            return 'flight',row['readyAt']
    return None,None


def judge(optical, training, output):
    with optical.open() as stream:
        head = json.loads(next(stream))
        mode,ready = startup(map(json.loads,stream),head['fps'])
    if mode is None:
        raise ValueError('No players or two-sided flight in this clip')
    if mode=='flight':
        result = plai_rig_flight.judge(optical,output)
    else:
        result = plai_rig_exchange.judge(optical,training,output)
    # An earlier call would imply knowing the startup mode retroactively.
    with (output/'events.jsonl').open() as stream:
        if any(q['availableAt']<ready for q in map(json.loads,stream)):
            raise ValueError('Decision before initialisation')
    policy = dict(schema='quartet-start-v1',latchedAt=ready,mode=mode,
                  scoreEligible=False,forecastSha256=result['forecastSha256'])
    (output/'startup.json').write_text(json.dumps(policy,indent=2))
    return policy


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for key in ('optical','training','output'):
        cli.add_argument(key,type=Path)
    print(json.dumps(judge(**vars(cli.parse_args())),indent=2))
