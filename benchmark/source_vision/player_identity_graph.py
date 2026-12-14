"""Offline four-slot graph clustering. No certified identity or scoring evidence."""
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix


def solve(banks, intervals, endpoints, anchors, cutoff=.65, edge_threshold=.46, time_limit=20, signed=False, negative_threshold=.68):
    n=len(banks); d=np.zeros((n,n)); conflicts=[]; edges=[]; negatives=[]
    for i in range(n):
        for j in range(i):
            v=np.linalg.norm(banks[i][:,None,:]-banks[j][None,:,:],axis=2)
            d[i,j]=d[j,i]=.5*(np.median(v.min(axis=0))+np.median(v.min(axis=1)))
            a,b=intervals[i]; c,e=intervals[j]
            overlap=a<=e and c<=b
            gap=max(a-e,c-b)
            motion=False
            if not overlap and gap<=1.5:
                x,y=(endpoints[j][1],endpoints[i][0]) if e<a else (endpoints[i][1],endpoints[j][0]); motion=np.linalg.norm(np.asarray(x)-y)>10*gap+.45
            if overlap or motion:conflicts.append((i,j))
            elif d[i,j]<edge_threshold:edges.append((i,j,edge_threshold-d[i,j]))
            elif signed and d[i,j]>negative_threshold:negatives.append((i,j,min(.20,(d[i,j]-negative_threshold)*.65)))
    # Limit soft links to mutual neighbourhoods, but compare every pair.
    top=[set(np.argsort(d[i]+np.eye(n)[i]*10)[:6]) for i in range(n)]
    edges=[(i,j,w) for i,j,w in edges if j in top[i] and i in top[j]]
    # A track may enter a cluster only if it can reach that seed along reliable graph edges.
    adj=[set() for _ in range(n)]
    for i,j,w in edges:adj[i].add(j);adj[j].add(i)
    reach={}
    for a,k in anchors.items():
        seen={a}; queue=[a]
        for i in queue:
            for j in adj[i]-seen:seen.add(j);queue.append(j)
        reach[k]=seen
    links=edges+negatives
    nv=5*n+4*len(links); obj=np.zeros(nv); lo=np.zeros(nv); hi=np.ones(nv)
    for i in range(n):
        for a,k in anchors.items():
            obj[5*i+k]=min(d[i,a],1.2)*.35
            if i not in reach[k] and d[i,a]>cutoff:hi[5*i+k]=0
        obj[5*i+4]=.28
    for i,k in anchors.items():lo[5*i+k]=hi[5*i+k]=1
    rr=[];cc=[];vv=[];lb=[];ub=[]
    def row(cols,vals,l,u):
        r=len(lb);rr.extend([r]*len(cols));cc.extend(cols);vv.extend(vals);lb.append(l);ub.append(u)
    for i in range(n):row(list(range(5*i,5*i+5)),[1]*5,1,1)
    for i,j in conflicts:
        for k in range(4):row([5*i+k,5*j+k],[1,1],0,1)
    for z,(i,j,w) in enumerate(links):
        for k in range(4):
            v=5*n+4*z+k;obj[v]=-min(.16,w*.55) if z<len(edges) else w;row([v,5*i+k],[1,-1],-np.inf,0);row([v,5*j+k],[1,-1],-np.inf,0)
            if signed:row([v,5*i+k,5*j+k],[1,-1,-1],-1,np.inf)
    A=coo_matrix((vv,(rr,cc)),shape=(len(lb),nv)).tocsr()
    r=milp(obj,integrality=np.ones(nv),bounds=Bounds(lo,hi),constraints=LinearConstraint(A,lb,ub),options={'time_limit':time_limit,'mip_rel_gap':.01})
    report=dict(pairs=n*(n-1)//2,edges=len(edges),negativeEdges=len(negatives),signed=signed,conflicts=len(conflicts),status='review',identityCertified=False,scoreEligible=False)
    if not r.success:return {},dict(report,message=str(r.message))
    picks=np.argmax(r.x[:5*n].reshape(n,5),axis=1); result={i:int(k) for i,k in enumerate(picks) if k<4}
    # Local confidence audit against alternative slots with fixed neighbours.
    # Reject weak decisions rather than pretending an optimum is a verified ID.
    neighbours=[[] for _ in range(n)]
    for i,j,w in edges:neighbours[i].append((j,min(.16,w*.55)));neighbours[j].append((i,min(.16,w*.55)))
    if signed:
        for i,j,w in negatives:neighbours[i].append((j,-w));neighbours[j].append((i,-w))
    bad=set()
    for i,k in result.items():
        if i in anchors:continue
        scores=[obj[5*i+p]-sum(w for j,w in neighbours[i] if result.get(j)==p) if hi[5*i+p] else 1e6 for p in range(4)]
        if min([scores[p] for p in range(4) if p!=k]+[.28])-scores[k]<.035:bad.add(i)
    for i in bad:result.pop(i)
    # Audit signed assignments again after weak support has been removed.
    if signed:
        while True:
            weak=[]
            for i,k in result.items():
                if i in anchors:continue
                scores=[obj[5*i+p]-sum(w for j,w in neighbours[i] if result.get(j)==p) if hi[5*i+p] else 1e6 for p in range(4)]
                if min([scores[p] for p in range(4) if p!=k]+[.28])-scores[k]<.035:weak.append(i)
            if not weak:break
            for i in weak:result.pop(i);bad.add(i)
    return result,dict(report,status='conditional_optimum',objective=float(r.fun),ambiguousRejected=len(bad),unassigned=n-len(result))
