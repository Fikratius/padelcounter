"""Offline evaluation only: reference labels never enter inference."""
import argparse, gzip, json, math
from collections import Counter
from pathlib import Path

def read(p):
    return json.loads(p.read_text())

def counts(rows):
    n=len(rows)
    source=sum(bool(r['sourcePresent']) for r in rows)
    rays=sum(bool(r['cameras']) for r in rows)
    stereo=sum(len(set(r['cameras']))>=2 for r in rows)
    selected=sum(bool(r['selectedIds']) for r in rows)
    gap=longest=0
    for r in rows:
        gap=0 if r['cameras'] else gap+1
        longest=max(gap,longest)
    return dict(frames=n,source=source,rays=rays,stereo=stereo,selected=selected,maxBlindFrames=longest)

def bottleneck(c, events):
    if not c['frames']:return 'outside_recording'
    if not c['source']:return '02_no_source_reconstruction'
    if not c['rays']:return '03_no_virtual_observation'
    if not c['selected']:return '03_no_selected_track'
    if not events:return '04_no_contact_candidate'
    return '04_unverified_event_or_context'

def analyze(ref,frames,timeline,referee):
    out=[]
    for r in ref['rows']:
        full=[f for f in frames if r['start']<=f['t']<=r['end']]
        t=(r.get('outcome') or {}).get('terminalTime',r['end'])
        local=[f for f in full if t-.75<=f['t']<=t+.75]
        ev=[e for e in timeline if t-.75<=e['t']<=t+.75 and e['kind']=='contact_candidate']
        c=counts(local)
        out.append(dict(id=r['id'],start=r['start'],end=r['end'],terminalAnchor=t,anchorKind='historical_terminal' if r.get('outcome') else 'author_interval_end_not_verified_terminal',referenceWinner=(r.get('outcome') or {}).get('winnerSide'),wholeInterval=counts(full),terminalWindow=c,contactCandidates=len(ev),contactKinds=dict(Counter(e.get('contactKind','unknown') for e in ev)),diagnostic=bottleneck(c,ev),refereeBlocker=referee.get('reason')))
    known=[r for r in out if r['referenceWinner'] is not None]
    return dict(mode='offline_diagnostic_not_inference',frames=len(frames),intervals=len(out),historicalWinners=len(known),allDiagnostics=dict(Counter(r['diagnostic'] for r in out)),historicalDiagnostics=dict(Counter(r['diagnostic'] for r in known)),rows=out,limitations=['Zero source reconstruction is not proof of absent raw ball pixels.','Local counts are not causal attribution or certified physical contacts.','Unlabelled interval ends are not verified point endings.','Reference outcomes are historical physical-side labels, not complete match score.'])

def main():
    p=argparse.ArgumentParser()
    p.add_argument('reference',type=Path);p.add_argument('replay',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args()
    with gzip.open(a.replay/'match-history-frames.jsonl.gz','rt') as f:
        frames=[{k:r[k] for k in ('frame','t','sourcePresent','cameras','selectedIds')} for r in map(json.loads,f)]
    if any(r['frame']!=i or (i and r['t']<=frames[i-1]['t']) for i,r in enumerate(frames)):raise ValueError('invalid recording clock')
    q=analyze(read(a.reference),frames,read(a.replay/'event-timeline.json')['events'],read(a.replay/'verified-input-referee.json'))
    a.output.write_text(json.dumps(q,indent=2))
    print(json.dumps({k:v for k,v in q.items() if k!='rows'},indent=2))
    for r in q['rows']:
        if r['referenceWinner'] is not None:print(r['id'],r['terminalWindow'],r['contactCandidates'],r['diagnostic'])
if __name__=='__main__':main()
