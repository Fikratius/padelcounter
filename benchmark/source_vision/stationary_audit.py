"""Reproduce causal stationary-reserve audit on pinned actual YOLO journals."""
import sys,math,json
from stereo import ROOT,load,dump
from stationary_context import annotate,ordered
def main(ap,bp,out):
    predictions=[load(ap),load(bp)];rows=[]
    for cam,d in zip(('1','2'),predictions):
        for s in d['segments']:
            marked=annotate(s['frames'])
            rows.append(dict(camera=cam,id=s['id'],split=s['split'],frames=len(marked),predictions=[dict(frame=f['frame'],raw=f['detections'],ranked=ordered(f['detections'])) for f in marked]))
    # Persist predictions before reading reference locations.
    dump(out,rows)
    refs={**load(ROOT/'real13/anchors.json'),**load(ROOT/'real15/anchors.json')}
    report={'rows':[],'total':{'marks':0,'raw5':0,'ranked5':0,'raw10':0,'ranked10':0,'raw15':0,'ranked15':0},'limitations':['Causal past-only image persistence; stationary candidates retained, not rejected.','Previously inspected 51 positive control marks; chosen thresholds exploratory.','No independent false-positive or trajectory/score verification.']}
    for r in rows:
        gt={f:(x,y) for f,x,y in refs.get(str(r['id']),{}).get(r['camera'],[])}
        stat=dict(camera=r['camera'],id=r['id'],marks=len(gt),frames=r['frames'],static=sum(n['persistentStationary'] for p in r['predictions'] for n in p['raw']),rankChanges=sum(bool(p['raw']) and p['raw'][0]!=p['ranked'][0] for p in r['predictions']),raw5=0,ranked5=0,raw10=0,ranked10=0,raw15=0,ranked15=0)
        for p in r['predictions']:
            f=p['frame']
            if f not in gt:continue
            for k in ('raw','ranked'):
                n=p[k][0] if p[k] else None
                if n:
                    e=math.dist(gt[f],(n['x'],n['y']))
                    for tol in (5,10,15):stat[k+str(tol)]+=int(e<=tol)
        for k in report['total']:report['total'][k]+=stat[k]
        report['rows'].append(stat)
    dump(str(out)+'.audit.json',report);print('STATIONARY_AUDIT '+json.dumps(report),flush=True)
if __name__=='__main__':main(*sys.argv[1:4])
