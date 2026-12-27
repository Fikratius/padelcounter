"""Conservative causal filtering of isolated Twin V3 detections.

Input is limited to the V3 pixel track and video geometry. In particular this
function has no access to the source ball, renderer labels or future frames.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def filtered(record, meta):
    if ((meta['width'],meta['height'],meta['fps']) != (1280,800,50)
            or record['fps'] != meta['fps'] or record.get('id') != 'pixels'
            or record.get('scoreEligible') is not False
            or record.get('mount') != meta['mount'] or record.get('supportFilter')):
        raise ValueError('expected unfiltered 50 Hz Twin detections')
    frames = np.array(record['frames'], dtype=np.float64)
    if frames.shape != (meta['count'],4,3) or not np.isfinite(frames).all():
        raise ValueError('invalid camera track')
    xy = frames[:,:,:2] * [1280,800]
    p = frames[:,:,2]
    active = p > 0
    if (p < 0).any() or (p > 1).any() or (np.abs(frames[:,:,:2][active]-.5)>.5).any():
        raise ValueError('invalid detection')
    # Keep confident seeds. A weaker measurement may instead be supported by
    # a moving target in the SAME view in the last 80 ms. All distances are
    # measured between actual detections, with no extrapolated candidates.
    keep = p >= .95
    for n in (1,2,3,4):
        dist = np.linalg.norm(xy[n:]-xy[:-n], axis=2)
        keep[n:] |= (p[:-n] >= .90) & (dist >= .7) & (dist <= 80*n)
    frames[active & ~keep] = (-1.,-1.,0.)
    return dict(record, frames=frames.tolist(), supportFilter='past-80ms-v1',
                scoreEligible=False)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('record','video','output'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    result = filtered(json.loads(args.record.read_text()),json.loads(args.video.read_text()))
    with args.output.open('x') as f:
        json.dump(result,f,allow_nan=False)
