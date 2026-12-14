"""Provisional same-ball surface-contact bridges between measured flight segments.
A geometry-consistent bridge is NOT certified identity or a point outcome.
"""
import json,sys,math
from continuous_track import surface_contacts
from stereo import ROOT,load,dump

def bridges(tracklets):
    proposals=[]
    # Tracklets already sorted in time, no artificial coordinate interpolation.
    for a in tracklets:
        aa=a['observations']
        if len(aa)<4:continue
        for b in tracklets:
            if a['id']==b['id']:continue
            bb=b['observations']
            if len(bb)<4:continue
            gap=bb[0]['t']-aa[-1]['t']
            if not 0<gap<=.10:continue
            if math.dist(aa[-1]['source']['xyz'],bb[0]['source']['xyz'])>min(.85,42*gap+.08):continue
            # Reuse the two-arc contact fit, but mark the linkage as provisional.
            tag=f"{a['id']}->{b['id']}"
            left=aa[-6:];right=bb[:6]
            rows=[{**q,'trackId':tag} for q in left+right]
            af={q['frame'] for q in left};bf={q['frame'] for q in right}
            es=[e for e in surface_contacts([{'id':tag,'observations':rows}],boundary_only=len(left))
                if set(e['preFrames']).issubset(af) and set(e['postFrames']).issubset(bf)]
            if not es:continue
            e=min(es,key=lambda q:q['arcGap']+q['preResidual']+q['postResidual'])
            proposals.append({**e,'fromTrack':a['id'],'toTrack':b['id'],'identityBridgeProvisional':True,'identityCertified':False})
    # Any competing near-simultaneous from/to association invalidates bridge.
    result=[]
    for p in proposals:
        rivals=[q for q in proposals if p is not q and abs(p['t']-q['t'])<=.15 and (p['fromTrack']==q['fromTrack'] or p['toTrack']==q['toTrack'])]
        if rivals:continue
        result.append(p)
    return dict(accepted=result,ambiguous=len(proposals)-len(result),hypotheses=len(proposals))

def main(inp,out):
    d=load(inp);pred=[]
    for r in d:
        b=bridges(r['tracklets'])
        pred.append(dict(id=r['id'],split=r['split'],variant=r['variant'],**b,withinTrackContacts=r['contacts']))
    dump(out,pred)
    report={'rows':pred,'total':{},'limitations':['Uses already selected tracklets; no proof of uninterrupted identity across a split.','Geometric support only; no clock certification, verified contact or scored point.']}
    for r in pred:
        q=report['total'].setdefault(r['variant'],{'accepted':0,'ambiguous':0,'hypotheses':0,'withinTrack':0})
        q['accepted']+=len(r['accepted']);q['ambiguous']+=r['ambiguous'];q['hypotheses']+=r['hypotheses'];q['withinTrack']+=len(r['withinTrackContacts'])
    print('CONTACT_BRIDGES '+json.dumps(report),flush=True)
if __name__=='__main__':main(*sys.argv[1:3])
