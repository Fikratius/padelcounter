"""Convert original appearance crop archives; never train on unknown labels."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

def prepare(inputs, out, holdout):
    xs, ys, groups = [], [], []
    for path in inputs:
        with np.load(path, allow_pickle=False) as d:
            p, t, y, g = (d[k] for k in ("patch","temporal","y","group"))
            if p.shape != (len(y),25,25,3) or t.shape != (len(y),2,25,25,3) or g.shape != y.shape:
                raise ValueError("invalid original crop archive")
            if p.dtype != np.uint8 or t.dtype != np.uint8 or not np.isin(y,[-1,0,1]).all():
                raise ValueError("invalid crop values")
            keep = np.isin(y,[0,1]) & ~np.isin(g,holdout)
            xs.append(np.concatenate([p[keep],t[keep,0],t[keep,1]],axis=-1).transpose(0,3,1,2).astype(np.float32)/255)
            ys.append(y[keep]); groups.append(g[keep])
    x,y,g = map(np.concatenate,(xs,ys,groups))
    if (y==1).sum()<8 or (y==0).sum()<32:
        raise ValueError("insufficient supervision")
    out.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out,x=x,y=y,group=g)
    return dict(dataset_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
                positive=int((y==1).sum()),negative=int((y==0).sum()),
                training_groups=sorted(map(int,set(g))),held_out_groups=sorted(holdout),
                sources=[hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in inputs])

if __name__ == "__main__":
    a=argparse.ArgumentParser()
    a.add_argument("inputs",nargs="+",type=Path)
    a.add_argument("--out",required=True,type=Path)
    a.add_argument("--holdout",required=True,nargs="+",type=int)
    args=a.parse_args()
    if args.out.suffix!=".npz": a.error("output must end in .npz")
    print(json.dumps(prepare(args.inputs,args.out,args.holdout),sort_keys=True))
