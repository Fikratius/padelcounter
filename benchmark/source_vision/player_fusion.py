"""Offline conditional roster linking from measured tracklets. Never score evidence."""
import argparse,gzip,json
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np


def fuse(rows, min_hits=3, max_distance=.65, margin=.12, anchor_bank=False, feature="color", global_assignment=False, graph_assignment=False, signed_graph=False, probabilistic=False):
    if feature not in ("color","neural","hybrid","sports","sports_hybrid"):raise ValueError("unknown feature")
    tracks=defaultdict(list); formations=defaultdict(list); last=-1.
    for r in rows:
        t=r['t']; ps=r['players']
        if not np.isfinite(t) or t<=last:raise ValueError('invalid player clock')
        last=t; ids=[p.get('trackletId') for p in ps if p.get('trackletId') is not None]
        if len(set(ids))!=len(ids):raise ValueError('duplicate tracklet in sample')
        for p in ps:
            if p.get('trackletId') is not None:tracks[p['trackletId']].append((t,p))
        if len(ps)==len(ids)==4 and sum(p['side']==-1 for p in ps)==2:
            formations[tuple(sorted(ids))].append((t,ps))
    eligible=[(v[min_hits-1][0],k,v[:min_hits]) for k,v in formations.items() if len(v)>=min_hits and v[min_hits-1][0]-v[0][0]<=2.]
    assigned={}; anchors={}; banks={}; slots={}; rejected=Counter(); initializedAt=None; solver=None; global_cost={}; seed_ids={}
    def desc(obs):
        def vector(p):
            c=np.asarray(p['appearance'],float)
            if feature=='color':return c
            sports=feature.startswith('sports'); e=np.asarray(p.get('sportsEmbedding' if sports else 'embedding',[]),float)
            if e.shape!=(512,) or p.get('sportsEmbeddingModel' if sports else 'embeddingModel')!=('osnet_x1_0_sportsmot' if sports else 'imagenet-resnet18-generic-v1') or not np.isfinite(e).all():raise ValueError('missing or incompatible embedding')
            if feature in ('neural','sports'):return e
            return np.concatenate([c/np.linalg.norm(c),e/np.linalg.norm(e)])/np.sqrt(2.)
        a=np.array([vector(p) for _,p in obs],float); v=np.median(a,axis=0); n=np.linalg.norm(v)
        if not np.isfinite(n) or n<1e-8:raise ValueError('invalid appearance')
        return v/n
    if eligible:
        initializedAt,_,seed=min(eligible,key=lambda v:v[0]); ordered=sorted(seed[0][1],key=lambda p:(p['side'],p['xy'][0]))
        for i,p in enumerate(ordered):
            k=p['trackletId']; a=[(t,q) for t,ps in seed for q in ps if q['trackletId']==k]; anchors[i]=desc(a); slots[i]=[k];assigned[k]=i;seed_ids[k]=i
            # Fixed seed-track exemplars, no learning from newly assigned fragments.
            obs=tracks[k]; indices=np.linspace(0,len(obs)-1,min(24,len(obs)),dtype=int); banks[i]=np.array([desc([obs[j]]) for j in indices])
        # All available evidence for the tracklet is offline; compare to the immutable seed only.
        for k,obs in sorted(tracks.items(),key=lambda q:q[1][0][0]):
            if k in assigned:continue
            if len(obs)<min_hits:rejected['short_tracklet']+=1;continue
            v=desc(obs); start,end=obs[0][0],obs[-1][0]
            if anchor_bank:
                indices=np.linspace(0,len(obs)-1,min(24,len(obs)),dtype=int); samples=np.array([desc([obs[j]]) for j in indices]); ranked=sorted((float(np.median(np.min(np.linalg.norm(samples[:,None,:]-bank[None,:,:],axis=2),axis=1))),i) for i,bank in banks.items())
            else:ranked=sorted((float(np.linalg.norm(v-a)),i) for i,a in anchors.items())
            global_cost[k]=[dict((j,d) for d,j in ranked)[j] for j in range(4)]
            d,i=ranked[0]
            if d>max_distance:rejected['appearance_distance']+=1;continue
            if ranked[1][0]-d<margin:rejected['appearance_ambiguity']+=1;continue
            if any(start<=tracks[j][-1][0] and end>=tracks[j][0][0] for j in slots[i]):rejected['overlap_conflict']+=1;continue
            compatible=True
            for j in slots[i]:
                other=tracks[j]; a,b=(other[-1],obs[0]) if other[-1][0]<start else (obs[-1],other[0]); dt=b[0]-a[0]
                if dt<=1.5 and np.linalg.norm(np.array(a[1]['xy'])-b[1]['xy'])>10*dt+.45:compatible=False;break
            if not compatible:rejected['motion_conflict']+=1;continue
            slots[i].append(k);assigned[k]=i
        if global_assignment:
            from player_global_assignment import assign
            keys=list(seed_ids)+list(global_cost); costs=[[0 if j==seed_ids[k] else 2 for j in range(4)] if k in seed_ids else global_cost[k] for k in keys]
            picks,solver=assign(costs,[(tracks[k][0][0],tracks[k][-1][0]) for k in keys],{i:seed_ids[k] for i,k in enumerate(keys) if k in seed_ids},cutoff=max_distance,margin=margin)
            assigned={keys[i]:j for i,j in picks.items()};rejected=Counter({'short_tracklet':len(tracks)-len(keys),'global_unassigned':len(keys)-len(assigned)})
        if graph_assignment or signed_graph:
            from player_identity_graph import solve
            keys=list(seed_ids)+list(global_cost); obs=[tracks[k] for k in keys]
            all_banks=[np.array([desc([o[j]]) for j in np.linspace(0,len(o)-1,min(12,len(o)),dtype=int)]) for o in obs]
            picks,solver=solve(all_banks,[(o[0][0],o[-1][0]) for o in obs],[(o[0][1]['xy'],o[-1][1]['xy']) for o in obs],{i:seed_ids[k] for i,k in enumerate(keys) if k in seed_ids},signed=signed_graph)
            assigned={keys[i]:j for i,j in picks.items()};rejected=Counter({'short_tracklet':len(tracks)-len(keys),'graph_unassigned':len(keys)-len(assigned)})
        if probabilistic:
            from player_probabilistic_graph import solve,make_bank
            keys=list(seed_ids)+list(global_cost);obs=[tracks[k] for k in keys];frames={r['t']:r['players'] for r in rows}
            banks=[make_bank(o,desc,frames) for o in obs]
            picks,solver=solve(banks,[(o[0][0],o[-1][0]) for o in obs],[(o[0][1]['xy'],o[-1][1]['xy']) for o in obs],{i:seed_ids[k] for i,k in enumerate(keys) if k in seed_ids})
            solver['trackletKeys']=keys;solver['bankModes']=sum(len(set(k for k,_,_ in b)) for b in banks)
            assigned={keys[i]:j for i,j in picks.items()};rejected=Counter({'short_tracklet':len(tracks)-len(keys),'probabilistic_unassigned':len(keys)-len(assigned)})
    result=[]; counts=Counter(); full=0; formation=0; detections=0
    for r in rows:
        ps=[]
        for p in r['players']:
            detections+=1; i=assigned.get(p.get('trackletId')); q=dict(p)
            if i is not None:q.update(persistentId=f'player-{i}',conditionalTeam=i//2);counts[i]+=1
            else:q.update(persistentId=None,conditionalTeam=None)
            ps.append(q)
        present=[p for p in ps if p['persistentId'] is not None]; full+=len(present)==4 and len(ps)==4
        formation+=len(present)==len(ps)==4 and len({p['conditionalTeam'] for p in present if p['side']==-1})==1 and len({p['conditionalTeam'] for p in present if p['side']==1})==1 and sum(p['side']==-1 for p in present)==2 and len({p['conditionalTeam'] for p in present})==2
        result.append(dict(r,players=ps,identityCertified=False,scoreEligible=False,associationMode='offline_conditional'))
    return result,dict(samples=len(rows),tracklets=len(tracks),assignedTracklets=len(assigned),detections=detections,assignedDetections=sum(counts.values()),fullRosterSamples=full,teamFormationSamples=formation,perPlayer=dict(counts),initializedAt=initializedAt,rejected=dict(rejected),identityCertified=False,scoreEligible=False,offline=True,anchorBank=anchor_bank,feature=feature,globalAssignment=global_assignment,graphAssignment=graph_assignment or signed_graph,signedGraph=signed_graph,probabilistic=probabilistic,solver=solver)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('journal',type=Path);p.add_argument('out',type=Path);p.add_argument('--anchor-bank',action='store_true');p.add_argument('--feature',choices=['color','neural','hybrid','sports','sports_hybrid'],default='color');p.add_argument('--global-assignment',action='store_true');p.add_argument('--graph-assignment',action='store_true');p.add_argument('--signed-graph',action='store_true');p.add_argument('--probabilistic',action='store_true');a=p.parse_args();rows=list(map(json.loads,gzip.open(a.journal,'rt')));result,report=fuse(rows,anchor_bank=a.anchor_bank,feature=a.feature,global_assignment=a.global_assignment,graph_assignment=a.graph_assignment,signed_graph=a.signed_graph,probabilistic=a.probabilistic);a.out.mkdir(parents=True,exist_ok=True)
    with gzip.open(a.out/'conditional-player-identities.jsonl.gz','wt') as f:
        for r in result:f.write(json.dumps(r,allow_nan=False)+'\n')
    (a.out/'identity-report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
