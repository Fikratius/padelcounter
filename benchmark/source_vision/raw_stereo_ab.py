"""Actual original pixel candidate audit across both cameras.
No annotations enter candidate generation, stereo fitting or hypothesis choice.
"""
import sys,json,math
from pathlib import Path
import numpy as np
from stereo import ROOT,load,dump,reconstruct
from flight_fit import fit

def idx_stereo(rows):
    idx={1:{},2:{}}
    for p in rows:
        for cam,f,uv in ((1,p['frame'],p['a']),(2,p['gopro_frame'],p['b'])):
            idx[cam].setdefault(f,[]).append(uv)
    return idx

def main(ap,bp,out):
    a,b=load(ap),load(bp)
    cal=[{k:np.asarray(v) for k,v in x.items()} for x in load(ROOT/'calibration.json')]
    refined=load(ROOT/'real15/refined.json');results=[];source={};raw={}
    for s in a['segments']:
        rid,folder=s['id'],s['split'];other=next(q for q in b['segments'] if q['id']==rid)
        aa,bb=s['frames'],other['frames']
        ia=[r['frame'] for r in aa];ib=[r['frame'] for r in bb];ta=[r['t'] for r in aa];tb=[r['t'] for r in bb]
        source[rid]={1:aa,2:bb}
        prior=load(ROOT/f'real13/stereo-{rid}.json')['offset'] if folder=='real13' else refined[str(rid)]['offset'] if folder=='real15' else 0
        for offset_name,offset in [('zero',0),('prior',prior)]:
            if folder=='known_net_control' and offset_name=='prior':continue
            for cap in (48,96):
                rows,all_pairs=reconstruct([r['candidates'][:cap] for r in aa],[r['candidates'][:cap] for r in bb],ta,tb,cal,offset,a['fps'],ia,ib)
                selected=fit(rows,tol=.30,min_support=6,margin=.10)
                raw[(rid,offset_name,cap)]=all_pairs
                results.append(dict(id=rid,split=folder,offset_name=offset_name,offset=offset,cap=cap,frames=rows,selected=selected))
        print('RAW_STEREO_WINDOW '+json.dumps({'id':rid,'panasonic_frames':len(aa),'gopro_frames':len(bb)}),flush=True)
    dump(out,{'source':'original_two_camera_pixels','segments':results,'clockCertified':False})
    # Audit is downstream of all predictions.
    anchors={k:load(ROOT/f'{k}/anchors.json') for k in ('real13','real15')}
    scores=[];totals={}
    for s in results:
        rid=s['id'];r={k:v for k,v in s.items() if k not in ('frames','selected')}
        r['published']=len(s['selected'])
        gt=anchors.get(s['split'],{}).get(str(rid))
        if not gt:
            r['net_positions']=[dict(t=q['t'],xyz=q['source']['xyz']) for q in s['selected'] if abs(q['t']-36.9)<=.5 and abs(q['source']['xyz'][1]-10)<1]
            scores.append(r);continue
        indexes={'stereo_all':idx_stereo(p for cs in raw[(rid,s['offset_name'],s['cap'])] for p in cs),'stereo8':idx_stereo(p for f in s['frames'] for p in f['candidates']),'flight_fit':idx_stereo(q['source'] for q in s['selected'])}
        r['marks']=sum(map(len,gt.values()))
        r['raw_camera']={}
        for cam,ms in gt.items():
            src={f['frame']:f['candidates'][:s['cap']] for f in source[rid][int(cam)]}
            n=sum(any(math.dist((x,y),p[:2])<=15 for p in src.get(f,[])) for f,x,y in ms)
            r['raw_camera'][cam]={'marks':len(ms),'correct':n}
        for name,idx in indexes.items():
            correct=wrong=missing=0
            for cam,ms in gt.items():
                for f,x,y in ms:
                    p=idx[int(cam)].get(f,[])
                    if any(math.dist((x,y),q)<=15 for q in p):correct+=1
                    elif p:wrong+=1
                    else:missing+=1
            r[name]={'correct':correct,'wrong':wrong,'missing':missing}
        key=f"{s['offset_name']}/cap{s['cap']}"
        total=totals.setdefault(key,dict(marks=0,panasonic_marks=0,gopro_marks=0,panasonic_raw=0,gopro_raw=0,stereo_all=0,stereo8=0,flight_correct=0,flight_wrong=0,flight_missing=0))
        total['marks']+=r['marks']
        for cam,k in [('1','panasonic'),('2','gopro')]:
            total[k+'_marks']+=r['raw_camera'][cam]['marks'];total[k+'_raw']+=r['raw_camera'][cam]['correct']
        for k in ('stereo_all','stereo8'):total[k]+=r[k]['correct']
        for k in ('correct','wrong','missing'):total['flight_'+k]+=r['flight_fit'][k]
        scores.append(r)
    report=dict(total=totals,rows=scores,limitations=['Actual original frame pixels, development windows only.','Raw and stereo oracle represent candidate availability, not identity.','Offsets historical or zero, not independently certified.','No complete match score or FIP award.'])
    dump(str(out)+'.audit.json',report);print('RAW_STEREO_AB '+json.dumps(report),flush=True)
if __name__=='__main__':main(*sys.argv[1:4])
