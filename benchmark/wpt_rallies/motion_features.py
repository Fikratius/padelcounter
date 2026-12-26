"""Shared 160x90 YUV player-motion features and portable forest inference."""
import numpy as np


def contextual(m,background):
    yy,xx=np.indices((90,160))
    court=(abs(xx-80)<(yy*.43+23))&(yy>=19)&(yy<78)
    if not len(m):
        return None
    if len(m)<32:
        m=np.concatenate([np.repeat(m[:1],32-len(m),axis=0),m])
    dy=np.abs(m.astype(np.int16)-background)
    fg=((dy[...,0]>25)|(dy[...,1]>23)|(dy[...,2]>32))&court
    mot=(np.abs(m[1:,:,:,0].astype(np.int16)-m[:-1,:,:,0])>22)&court
    out={}
    for name,mask in (('N',(yy>=43)&court),('F',(yy<43)&court)):
        y,x=np.nonzero(mask)
        fg1=fg[:,y,x]
        motion=mot[:,y,x]
        den=fg1.sum(1).clip(min=1)
        cy=(fg1*y).sum(1)/den
        cx=(fg1*x).sum(1)/den
        sx=np.sqrt((fg1*((x-cx[:,None])**2)).sum(1)/den)
        for i in (4,9,16):
            a={'xspread':np.median(sx[-i:]),'middle':np.median(np.abs(cx[-i:]-80)),
               'depth':np.median(cy[-i:]),'forward':np.median(cy[-i:])-np.median(cy[-2*i:-i]),
               'converge':np.median(sx[-i:])-np.median(sx[-2*i:-i]),
               'motion':motion[-i:].sum(1).mean(),'relativeMotion':motion[-i:].sum(1).mean()/max(1,motion[-20:].sum(1).mean()),
               'present':float(np.median(den[-i:]))}
            out.update({name+str(i)+'_'+k:round(float(v),4) for k,v in a.items()})
    return out


def vote(f,model):
    def tree(t):
        while isinstance(t,list):
            i,threshold,left,right=t
            t=left if np.float32(f[model['keys'][i]])<=float(threshold) else right
        return t
    return round(float(np.mean([tree(t) for t in model['trees']])),6)
