"""Contact-aware independent image links. All contacts remain hypotheses.
The optional calibrated single-view physical fit is a diagnostic only:
it cannot certify depth, contact identity or a point.
"""
import numpy as np
from mono_tracks import poly_fit,predict

def _fit(obs):
    t=np.array([q['t'] for q in obs]);uv=np.array([q['uv'] for q in obs])
    c=float(t.mean());coef=poly_fit(t,uv,c,degree=2)
    err=np.linalg.norm(predict(coef,t,c)-uv,axis=1)
    if t[-1]-t[0]<.055 or np.max(err)>5.5 or np.median(err)>2.8:return None
    return c,coef

def contact_edge(a,b):
    A={q['frame']:q for q in a['observations']};B={q['frame']:q for q in b['observations']}
    common=A.keys()&B.keys()
    if any(A[k]['index']!=B[k]['index'] for k in common):return None
    if len(common)>3 or b['start']<a['end']-.041 or b['start']>a['end']+.080001:return None
    lo=min(a['end'],b['start']);hi=max(a['end'],b['start'])
    left=[q for q in a['observations'] if q['t']<=lo+1e-8][-10:]
    right=[q for q in b['observations'] if q['t']>=hi-1e-8][:10]
    if min(len(left),len(right))<5:return None
    af,bf=_fit(left),_fit(right)
    if af is None or bf is None:return None
    ca,va=af;cb,vb=bf
    ts=np.linspace(lo,hi,max(2,int(np.ceil((hi-lo)/.004))+1))
    pa,pb=predict(va,ts,ca),predict(vb,ts,cb)
    errs=np.linalg.norm(pa-pb,axis=1);k=int(np.argmin(errs));t=float(ts[k])
    u=va[1]+(t-ca)*va[2];v=vb[1]+(t-cb)*vb[2]
    su,sv=np.linalg.norm(u),np.linalg.norm(v);dv=np.linalg.norm(u-v)
    limit=3.5+35*max(0.,b['start']-a['end'])
    if errs[k]>limit or not (25<=su<=2300 and 25<=sv<=2300):return None
    if dv<max(80,.4*max(su,sv)):return None
    # A smooth acceleration must not be relabelled as a contact.
    allobs={q['frame']:q for q in left+right};obs=list(sorted(allobs.values(),key=lambda q:q['t']))
    tt=np.array([q['t'] for q in obs]);uv=np.array([q['uv'] for q in obs]);cc=float(tt.mean())
    smooth=np.linalg.norm(predict(poly_fit(tt,uv,cc),tt,cc)-uv,axis=1)
    # A cusp must improve the measured fit by more than the extra degrees
    # of freedom. Nominal 0.75 px noise is a research assumption.
    d=tt-t;X=np.column_stack([np.ones(len(tt)),d,.5*d*d,np.maximum(0,d)])
    kink=X@np.linalg.lstsq(X,uv,rcond=None)[0]-uv
    gain=(float(np.sum(smooth**2))-float(np.sum(kink**2)))/.75**2-3*np.log(2*len(tt))
    if gain<5 or np.max(np.linalg.norm(kink,axis=1))>5.5:return None
    return dict(kind='contact_hypothesis',t=t,fromT=a['end'],toT=b['start'],gap=max(0.,b['start']-a['end']),uv=((pa[k]+pb[k])/2).tolist(),positionMismatch=float(errs[k]),impulseFitGain=float(gain),velocityBefore=u.tolist(),velocityAfter=v.tolist(),penalty=float(4.5+errs[k]/limit),contactType='unknown_impulse',confirmed=False,identityCertified=False,scoreEligible=False)

def physical_candidates(a,b,link,cal):
    # Fit two continuous gravitational arcs to measured rays of ONE camera
    # at candidate surface contacts. No points from this fit are published.
    from stereo import rays
    from mono_stereo import projection
    R=.0325;G=np.array([0.,0.,-9.81]);C=np.asarray(cal['C'])
    left=a['observations'][-8:];right=b['observations'][:8]
    lo=min(a['end'],b['start']);hi=max(a['end'],b['start'])
    left=[q for q in left if q['t']<=lo+1e-8];right=[q for q in right if q['t']>=hi-1e-8]
    if min(len(left),len(right))<5:return []
    obs=left+right;uv=np.array([q['uv'] for q in obs]);tt=np.array([q['t'] for q in obs])
    u=rays(cal,uv);M=np.eye(3)[None,:,:]-u[:,:,None]*u[:,None,:]
    I=np.broadcast_to(np.eye(3),(len(obs),3,3))
    surfaces=[('floor',2,R,1),('back_glass_near',1,R,1),('back_glass_far',1,20-R,-1),('side_boundary_left',0,R,1),('side_boundary_right',0,10-R,-1)]
    found=[]
    for name,axis,p,sign in surfaces:
        best=None
        for t in np.linspace(lo,hi,max(2,int(np.ceil((hi-lo)/.008))+1)):
            d=tt-t;pre=np.r_[np.ones(len(left)),np.zeros(len(right))];post=1-pre
            H=np.concatenate([I,d[:,None,None]*I*pre[:,None,None],d[:,None,None]*I*post[:,None,None]],axis=2)
            X=(M@H).reshape(-1,9);Y=np.einsum('nij,nj->ni',M,C-.5*d[:,None]**2*G).ravel()
            Y=Y-X[:,axis]*p;keep=[i for i in range(9) if i!=axis]
            sol,_,rank,_=np.linalg.lstsq(X[:,keep],Y,rcond=None)
            if rank<8:continue
            q=np.insert(sol,axis,p);pos=q[:3];va=q[3:6];vb=q[6:9]
            if not np.all(np.isfinite(q)) or max(np.linalg.norm(va),np.linalg.norm(vb))>45:continue
            if va[axis]*sign>=-.3 or vb[axis]*sign<=.1:continue
            ratio=-vb[axis]/va[axis]
            if not .08<=ratio<=1.2:continue
            if max(abs(va[j]-vb[j]) for j in range(3) if j!=axis)>5:continue
            xyz=np.einsum('nij,j->ni',H,q)+.5*d[:,None]**2*G
            if np.any(xyz<[-.10,-.10,-.03]) or np.any(xyz>[10.10,20.10,7.]):continue
            if axis!=2 and not R<=pos[2]<=3.05:continue
            if axis==0 and min(pos[1],20-pos[1])>4.1:continue
            if np.any(np.sum((xyz-C)*u,axis=1)<=0):continue
            err=np.linalg.norm(projection(cal,xyz)-uv,axis=1)
            if np.median(err)>3.5 or np.max(err)>7:continue
            result=dict(surface=name,t=float(t),xyz=pos.tolist(),medianResidual=float(np.median(err)),peakResidual=float(np.max(err)),normalRestitution=float(ratio),confirmed=False,scoreEligible=False)
            if best is None or result['medianResidual']<best['medianResidual']:best=result
        if best:found.append(best)
    return sorted(found,key=lambda q:q['medianResidual'])
