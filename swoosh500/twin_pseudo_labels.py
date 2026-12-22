"""Conservative candidate labels from reconstructed Twin pixels, never real ground truth."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def select(samples, channels):
    if len(channels)!=4 or len({len(c) for c in channels})!=1:
        raise ValueError('four synchronized label streams required')
    gt=np.asarray([r[:4] for frame in zip(*channels,strict=True) for r in frame],float)
    available=np.asarray(samples['available'],bool)
    idx=np.asarray(samples['index'])
    if len(gt)!=len(available) or np.any(idx<0) or np.any(idx>=len(gt)):
        raise ValueError('invalid candidate clock')
    visible=np.isfinite(gt).all(axis=1)&(gt[:,2]>0)&(gt[:,3]>=.8)&available
    stereo=visible.reshape(-1,4).sum(axis=1)>=2
    trusted=visible[idx]&stereo[idx//4]
    error=np.linalg.norm(gt[idx,:2]-samples['xy'],axis=1)
    radius=np.maximum(3.,.55*gt[idx,2])
    positive=trusted&(error<=radius)
    negative=trusted&(error>=np.maximum(12.,3*gt[idx,2]))
    keep=positive|negative
    return keep,positive[keep].astype(np.uint8)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('pixels','truth','out'): p.add_argument(name,type=Path)
    p.add_argument('--match-id',required=True)
    a=p.parse_args()
    from benchmark.twin.proposals import extract
    samples=extract(a.pixels)
    keep,y=select(samples,json.loads(a.truth.read_text())['channels'])
    a.out.mkdir(parents=True,exist_ok=False)
    target=a.out/'candidates.npz'
    np.savez_compressed(target,patches=samples['patches'][keep],index=samples['index'][keep],xy=samples['xy'][keep],y=y)
    (a.out/'manifest.json').write_text(json.dumps(dict(match_id=a.match_id,source='reconstructed_virtual_pixels',physicalCapture=False,independentGroundTruth=False,trainingEligible=False,positives=int(y.sum()),negatives=int(len(y)-y.sum()),excluded=int((~keep).sum()),sha256=hashlib.sha256(target.read_bytes()).hexdigest()),indent=2))

if __name__=='__main__': main()
