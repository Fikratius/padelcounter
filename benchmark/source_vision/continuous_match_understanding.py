"""Offline match-wide behavior and serve/rally hypotheses.
Original source observations and virtual SWOOSH rays are separate lanes.
No human reference, known winner, or expected serve order in inference.
"""
import argparse,bisect,gzip,json,math
from pathlib import Path
from collections import Counter
import numpy as np
from serve_departure_audit import source_ball,virtual_ball,flight
from serve_gap_audit import post_fit

def stamp(t):
    t=max(0,int(t));return f'{t//3600:02}:{t//60%60:02}:{t%60:02}'
def tagged(kind,t,**kw):
    return dict(kind=kind,t=t,timecode=stamp(t),confirmed=False,scoreEligible=False,**kw)
def nearest(rows,ts,t):
    j=bisect.bisect_left(ts,t)
    return min((rows[k] for k in (j-1,j) if 0<=k<len(rows)),key=lambda q:abs(q['t']-t),default=None)

def behavior(rows):
    previous={};states=[];events=[];last=None;run=None;mapping=None;maprun=[];lastMap=None
    for r in rows:
        t=r['t'];ps=r['players'];speeds={};known={}
        for p in ps:
            k=p.get('trackletId')
            if k is None:continue
            if k in previous:
                u,xy=previous[k];dt=t-u
                if .01<=dt<=.65:
                    v=math.dist(xy,p['xy'])/dt
                    if v<=10:speeds[k]=v
            previous[k]=(t,p['xy'])
            if p.get('persistentId') is not None:known[p['persistentId']]=p
        previous={k:v for k,v in previous.items() if t-v[0]<=1.5}
        n=len(speeds)
        status='unknown'
        if n>=2:
            vv=list(speeds.values())
            if max(vv)<=.65:status='quiet'
            elif max(vv)>=1.8:status='active'
            else:status='transitional'
        if last is not None and t-last>.65:
            if run:events.append(tagged('behavior_interval',run['start'],end=last,state=run['state'],samples=run['n']))
            run=None
            events.append(tagged('player_observation_gap',last,end=t))
        if not run or status!=run['state']:
            if run:events.append(tagged('behavior_interval',run['start'],end=last,state=run['state'],samples=run['n']))
            run=dict(start=t,state=status,n=0)
        run['n']+=1
        sides=[{p['conditionalTeam'] for p in known.values() if p['side']==s} for s in (-1,1)]
        m=None
        if len(known)==4 and all(len(x)==1 for x in sides) and sides[0]!=sides[1] and sum(p['side']==-1 for p in known.values())==2:
            m=next(iter(sides[0]))
        if m is None or mapping!=m or last is None or t-last>.65:
            maprun=[];mapping=m
        if m is not None:
            maprun.append(t)
            if len(maprun)>=3 and t-maprun[0]>=.4 and lastMap!=m:
                events.append(tagged('initial_side_mapping_candidate' if lastMap is None else 'side_change_candidate',maprun[0],nearTeam=m,previousNearTeam=lastMap,evidenceTimes=maprun[-3:],identityCertified=False))
                lastMap=m
        states.append(dict(r,speeds=speeds,activity=status,conditionalNearTeam=m))
        last=t
    if run:events.append(tagged('behavior_interval',run['start'],end=last,state=run['state'],samples=run['n']))
    return states,events

def server_context(t,xyz,side,states,ts):
    r=nearest(states,ts,t)
    if r is None or abs(r['t']-t)>.26:return None
    ps=r['players'];near=sorted([(math.dist(p['xy'],xyz[:2]),j,p) for j,p in enumerate(ps) if p['side']==side],key=lambda q:q[0])
    if not near or near[0][0]>1.8:return None
    d,_,p=near[0]
    if len(near)>1 and near[1][0]-d<.35:return None
    if abs(p['xy'][1]-10)<6.65:return None
    if not any(q['side']==-side and (q['xy'][0]-5)*(p['xy'][0]-5)<0 and abs(q['xy'][1]-10)>=4 for q in ps):return None
    k=p.get('trackletId')
    earlier=[s for s in states[max(0,bisect.bisect_left(ts,t-1.6)):bisect.bisect_right(ts,t)] if k is not None and s['speeds'].get(k,99)<=1.2]
    prep=bool(earlier)
    return dict(playerSampleTime=r['t'],serverXY=p['xy'],serverLocalTracklet=k,conditionalPlayerId=p.get('persistentId'),conditionalTeam=p.get('conditionalTeam'),court=('left' if (p['xy'][0]<5)==(side==-1) else 'right'),playerDistance=d,priorSlowPlayer=prep,teamCertified=False)

def serve_scan(ball,states):
    ts=[r['t'] for r in states];out=[];counts=Counter()
    for i,b in enumerate(ball):
        t=b['t'];seg=[p for p in ball[i:i+5] if p['t']-t<=.18]
        f=None
        for n in range(len(seg),2,-1):
            f=flight(seg[:n])
            if f:break
        if f:
            counts['departures']+=1
            ctx=server_context(t,f['xyz'],f['side'],states,ts)
            if ctx and ctx['priorSlowPlayer']:
                out.append(tagged('serve_candidate',t,interval=[t,f['end']],method='outgoing_flight_and_player_preparation',side=f['side'],ballTrack=f['track'],attemptNumber=None,legal=None,**ctx))
        if i<3 or i+3>len(ball):continue
        pre=ball[i-3:i];a=pre[-1];gap=t-a['t'];s=-1 if a['xyz'][1]<10 else 1
        if not .07<=gap<=.45 or a['t']-pre[0]['t']>.18 or len({p['track'] for p in pre})!=1 or max(math.dist(p['xyz'],a['xyz']) for p in pre)>.55:continue
        if abs(a['xyz'][1]-10)<6.65 or not .03<=a['xyz'][2]<=1.35:continue
        ctx=server_context(a['t'],a['xyz'],s,states,ts)
        if not ctx:continue
        for n in range(min(5,len(ball)-i),2,-1):
            q=post_fit(ball[i:i+n])
            if q is None:continue
            p,v=q
            if -s*(p[1]-a['xyz'][1])<1.8 or -s*v[1]<6 or s*(p[1]-10)<-.1:continue
            d=(a['xyz'][1]-p[1])/v[1]
            if not -gap-.06<=d<=-.02:continue
            xyz=p+d*v+np.array([0,0,-4.905*d*d])
            if np.linalg.norm(xyz-a['xyz'])>.9:continue
            out.append(tagged('serve_candidate',a['t'],interval=[a['t'],t],method='pre_post_contact_bracket',side=s,ballTrack=b['track'],attemptNumber=None,legal=None,**ctx));break
    unique=[]
    for e in sorted(out,key=lambda e:e['t']):
        if unique and e['t']-unique[-1]['t']<.55 and e['side']==unique[-1]['side']:continue
        unique.append(e)
    return unique,dict(counts)

def motion_fragments(ball):
    fragments=[];run=[]
    def finish():
        if len(run)<3:return
        start,end=run[0]['t'],run[-1]['t']
        if end-start<.04-1e-8:return
        speed=[math.dist(a['xyz'],b['xyz'])/(b['t']-a['t']) for a,b in zip(run,run[1:])]
        if np.median(speed)>=2:
            fragments.append(dict(start=start,end=end,track=run[0]['track'],samples=len(run),crossed=any((a['xyz'][1]-10)*(b['xyz'][1]-10)<0 for a,b in zip(run,run[1:]))))
    for p in ball:
        if run and (p['track']!=run[-1]['track'] or p['t']-run[-1]['t']>.12+1e-8 or math.dist(p['xyz'],run[-1]['xyz'])>45*(p['t']-run[-1]['t'])+.12):finish();run=[]
        run.append(p)
    finish()
    return fragments

def timeline(ball,states,beh,serves,duration):
    fragments=motion_fragments(ball)
    quiet=[e for e in beh if e['kind']=='behavior_interval' and e['state']=='quiet' and e['end']-e['t']>=.8 and e['samples']>=3]
    events=[];active=None
    # Match-wide chronological evidence; an unknown interval never resets score.
    for e in sorted([*serves,*[tagged('observed_motion_fragment',f['start'],end=f['end'],track=f['track'],samples=f['samples'],crossed=f['crossed']) for f in fragments],*[tagged('quiet_interval',q['t'],end=q['end'],samples=q['samples']) for q in quiet]],key=lambda e:(e['t'],e['kind'])):
        if e['kind']=='serve_candidate':
            if active:events.append(tagged('unresolved_attempt_end',e['t'],attemptId=active['id'],winner=None,reason='subsequent_serve_candidate_not_terminal_proof'))
            e=dict(e,id='attempt-'+str(sum(q['kind']=='serve_candidate' for q in events)+1));active=e
        elif e['kind']=='observed_motion_fragment':
            if active and e['track']==active['ballTrack'] and e['t']-active['interval'][1]<=1.0 and e['crossed']:
                events.append(tagged('rally_start_candidate',e['t'],attemptId=active['id'],end=e['end'],legalServe=None))
        else:
            # Ball absence is not evidence that play stopped.
            if not any(f['start']<=e['end'] and f['end']>=e['t'] for f in fragments):
                e=dict(e,kind='pause_candidate',alternatives=['between_points','between_attempts','unobserved_play','break'])
                if active and e['t']>active['interval'][1]:
                    events.append(tagged('rally_end_candidate',e['t'],attemptId=active['id'],winner=None,reason='quiet_players_and_no_observed_motion'));active=None
            else:e=dict(e,kind='quiet_with_ball_motion')
        events.append(e)
    if active:events.append(tagged('unresolved_attempt_end',duration,attemptId=active['id'],winner=None,reason='recording_end'))
    return sorted(events,key=lambda e:e['t'])

def run(a):
    rows=list(map(json.loads,gzip.open(a.players,'rt')))
    states,beh=behavior(rows);duration=4388.04
    out=dict(duration=duration,playerSamples=len(rows),behaviorCounts=Counter(e['kind'] if e['kind']!='behavior_interval' else e['state'] for e in beh),behaviorEvents=beh,lanes={},officialScore=None,confirmedPoints=0,scoreEligible=False,limitations=['Offline conditional identity uses full tracklets.','Player proposals come from original source camera, not actual SWOOSH player images.','No independent identity, serve, pause or terminal certificates.','Unobserved play cannot be excluded. No automatic point award.'])
    for name,b in [('source',source_ball(a.source)),('virtual',virtual_ball(a.virtual))]:
        ball=list(b);serves,c=serve_scan(ball,states);events=timeline(ball,states,beh,serves,duration)
        out['lanes'][name]=dict(ballSamples=len(ball),serveScan=c,events=events,counts=Counter(e['kind'] for e in events),serves=serves)
        print(name,json.dumps(dict(ballSamples=len(ball),counts=out['lanes'][name]['counts'],serves=[(e['timecode'],e['conditionalPlayerId'],e['conditionalTeam'],e['method']) for e in serves])),flush=True)
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False))
    print('BEHAVIOR',json.dumps(out['behaviorCounts']),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('players','source','virtual','out'):p.add_argument(k,type=Path)
    run(p.parse_args())
