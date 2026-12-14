"""Experimental offline identity graph. Uncalibrated scores are not probabilities."""
import numpy as np
from scipy.special import expit
from scipy.optimize import milp, Bounds, LinearConstraint, minimize
from scipy.sparse import coo_matrix

def iou(a,b):
    x,y,w,h=a; X,Y,W,H=b
    s=max(0,min(x+w,X+W)-max(x,X))*max(0,min(y+h,Y+H)-max(y,Y))
    return s/max(1e-8,w*h+W*H-s)

def quality(p,others):
    # Box overlap is only a proxy for occlusion; no visibility or pose oracle.
    if 'box' not in p:return .5
    x,y,w,h=p['box']; overlap=max((iou(p['box'],q['box']) for q in others if q is not p and 'box' in q),default=0.)
    return float(np.clip(np.clip(p.get('score',.5),0,1)*min(1,h/90)*(1-.8*overlap),.05,1))

def make_bank(obs,desc,frames,max_modes=4):
    # Near/far perspective and bounding-box aspect are view proxies, NOT measured body yaw.
    groups={}
    for t,p in obs:
        w,h=p.get('box',[0,0,1,2])[2:]; key=(p['side'],w/max(h,1e-6)>.46)
        groups.setdefault(key,[]).append((quality(p,frames[t]),desc([(t,p)])))
    bank=[]
    for key,items in sorted(groups.items())[:max_modes]:
        # Quality-ranked, bounded exemplars per mode; no self-training from assigned IDs.
        items=sorted(items,key=lambda q:-q[0])[:6]
        bank.extend((key,q,v) for q,v in items)
    return bank

def pair_features(a,b):
    A=np.array([v for _,_,v in a]);B=np.array([v for _,_,v in b]); qa=np.array([q for _,q,_ in a]);qb=np.array([q for _,q,_ in b])
    d=np.linalg.norm(A[:,None,:]-B[None,:,:],axis=2)
    same=np.array([[k==l for l,_,_ in b] for k,_,_ in a])
    # Cross-view matches allowed, with a small uncertainty penalty.
    cost=d+.07*(~same)+.12*(1-np.sqrt(qa[:,None]*qb[None,:]))
    ia=cost.argmin(axis=1);ib=cost.argmin(axis=0)
    distance=.5*(np.average(d[np.arange(len(a)),ia],weights=qa)+np.average(d[ib,np.arange(len(b))],weights=qb))
    q=float(np.sqrt(qa.mean()*qb.mean())); view=float(.5*(same[np.arange(len(a)),ia].mean()+same[ib,np.arange(len(b))].mean()))
    return np.array([distance,q,view],float)

def calibrate(features,labels):
    """Fit logistic map on independent, disjoint labelled track pairs only; validate separately."""
    X=np.asarray(features,float);y=np.asarray(labels,int)
    if X.ndim!=2 or X.shape[1]!=3 or len(X)!=len(y) or len(y)<20 or set(y)!={0,1} or not np.isfinite(X).all():raise ValueError('need independent labelled positive and negative pairs')
    A=np.column_stack([np.ones(len(X)),X])
    def f(w):
        z=A@w;return np.logaddexp(0,z).sum()-y@z+.1*np.dot(w[1:],w[1:])
    r=minimize(f,np.zeros(4),method='BFGS')
    if not r.success:raise ValueError('calibration fit failed')
    return r.x

def solve(banks,intervals,endpoints,anchors,coefficients=None,k_best=3,time_limit=8):
    n=len(banks); conflicts=[]; pairs=[]; D=np.zeros((n,n)); features=[]
    for i in range(n):
        for j in range(i):
            f=pair_features(banks[i],banks[j]); features.append(f)
            # Heuristic log-odds; explicitly NOT calibrated on this match.
            z=float(np.r_[1,f]@coefficients) if coefficients is not None else float((.55-f[0])*8*(.35+.65*f[1])+.15*f[2])
            p=float(expit(z));D[i,j]=D[j,i]=p
            a,b=intervals[i];c,e=intervals[j];gap=max(a-e,c-b)
            overlap=a<=e and c<=b
            motion=False
            if not overlap and gap<=1.5:
                x,y=(endpoints[j][1],endpoints[i][0]) if e<a else (endpoints[i][1],endpoints[j][0]); motion=np.linalg.norm(np.asarray(x)-y)>10*gap+.45
            if overlap or motion:conflicts.append((i,j))
            else:pairs.append((i,j,z))
    # Bound soft edges for tractable k-best MILP; all physical conflicts retained.
    top=[set(np.argsort(-np.abs(D[i]-.5))[:9])-{i} for i in range(n)]
    links=[(i,j,float(np.clip(z,-2,2))*.18) for i,j,z in pairs if (j in top[i] or i in top[j]) and abs(z)>.35]
    nv=5*n+4*len(links);obj=np.zeros(nv);lo=np.zeros(nv);hi=np.ones(nv)
    for i in range(n):
        for a,k in anchors.items():obj[5*i+k]=.35*(1-D[i,a]) if i!=a else 0
        obj[5*i+4]=.22
    for i,k in anchors.items():lo[5*i+k]=hi[5*i+k]=1
    rr=[];cc=[];vv=[];lb=[];ub=[]
    def row(cols,vals,l,u):
        r=len(lb);rr.extend([r]*len(cols));cc.extend(cols);vv.extend(vals);lb.append(l);ub.append(u)
    for i in range(n):row(list(range(5*i,5*i+5)),[1]*5,1,1)
    for i,j in conflicts:
        for k in range(4):row([5*i+k,5*j+k],[1,1],0,1)
    for z,(i,j,w) in enumerate(links):
        for k in range(4):
            v=5*n+4*z+k;obj[v]=-w
            row([v,5*i+k],[1,-1],-np.inf,0);row([v,5*j+k],[1,-1],-np.inf,0);row([v,5*i+k,5*j+k],[1,-1,-1],-1,np.inf)
    hypotheses=[];termination='requested_count'
    for _ in range(k_best):
        A=coo_matrix((vv,(rr,cc)),shape=(len(lb),nv)).tocsr()
        r=milp(obj,integrality=np.ones(nv),bounds=Bounds(lo,hi),constraints=LinearConstraint(A,lb,ub),options={'time_limit':time_limit,'mip_rel_gap':0.})
        if not r.success:termination=str(r.message);break
        picks=np.argmax(r.x[:5*n].reshape(n,5),axis=1)
        hypotheses.append((float(r.fun),picks))
        row([5*i+int(k) for i,k in enumerate(picks)],[1]*n,-np.inf,n-1)
    # Agreement of finite alternatives is not a posterior; reject weak direct/graph support.
    result={}; rejected=0
    if len(hypotheses)>=2:
        best=hypotheses[0][1]
        for i,k in enumerate(best):
            if k>=4:continue
            if i in anchors:result[i]=int(k);continue
            if not all(p[i]==k for _,p in hypotheses):rejected+=1;continue
            same=[D[i,j] for j in range(n) if j!=i and best[j]==k and (i,j) not in conflicts and (j,i) not in conflicts]
            if not same or max(same)<.63:rejected+=1;continue
            result[i]=int(k)
    return result,dict(status='conditional_consensus' if len(hypotheses)>=2 else 'review',pairs=len(features),positiveEdges=sum(w>0 for _,_,w in links),negativeEdges=sum(w<0 for _,_,w in links),conflicts=len(conflicts),hypotheses=len(hypotheses),objectives=[v for v,_ in hypotheses],hypothesisAssignments=[p.tolist() for _,p in hypotheses],termination=termination,ambiguousRejected=rejected,unassigned=n-len(result),calibrated=False,calibrationCoefficientsProvided=coefficients is not None,identityCertified=False,scoreEligible=False)
