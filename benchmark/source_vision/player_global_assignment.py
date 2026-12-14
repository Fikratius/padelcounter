"""Global offline tracklet assignment with explicit abstention; not certified identity."""
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import lil_matrix

def assign(cost, intervals, anchors, cutoff=.65, margin=.12, time_limit=30):
    cost=np.asarray(cost,float); n,k=cost.shape
    if k!=4 or len(intervals)!=n or not np.isfinite(cost).all():raise ValueError('invalid assignment input')
    # Four player slots and an unassigned option. Do not force roster completion.
    obj=np.column_stack([cost,np.full(n,cutoff)]).ravel(); lo=np.zeros(n*5);hi=np.ones(n*5)
    for i in range(n):
        for j in range(4):
            if cost[i,j]>cutoff or np.min(np.delete(cost[i],j))-cost[i,j]<margin:hi[5*i+j]=0
    for i,j in anchors.items():lo[5*i+j]=hi[5*i+j]=1
    rows=[];lower=[];upper=[]
    for i in range(n):rows.append(list(range(5*i,5*i+5)));lower.append(1);upper.append(1)
    for i in range(n):
        for j in range(i):
            a,b=intervals[i];c,d=intervals[j]
            if a<=d and c<=b:
                for p in range(4):rows.append([5*i+p,5*j+p]);lower.append(0);upper.append(1)
    A=lil_matrix((len(rows),n*5))
    for i,cols in enumerate(rows):A[i,cols]=1
    r=milp(obj,integrality=np.ones(n*5),bounds=Bounds(lo,hi),constraints=LinearConstraint(A.tocsr(),lower,upper),options={'time_limit':time_limit})
    if not r.success:return {},dict(status='review',message=str(r.message))
    picks=np.argmax(r.x.reshape(n,5),axis=1);return {i:int(p) for i,p in enumerate(picks) if p<4},dict(status='conditional_optimum',objective=float(r.fun),unassigned=int(sum(picks==4)),identityCertified=False,scoreEligible=False)
