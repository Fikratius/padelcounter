"""Offline evidence for fixed court ends from projected, doubly masked 6 Hz YUV.

Sample two frames a second. Learn two distinctive foreground chroma bands on
the first four 15-second blocks only. Test the same and reversed assignments
on disjoint subsequent blocks. Confidence is the fraction of *all* test blocks
supporting the initial assignment, not a probability or identity verification.
A clothing change, poor lighting, occlusion or similar apparel can defeat this.
"""
import numpy as np

from benchmark.plai_blind.replay import projection

BLOCK = 30
CALIBRATION = 4


def _presence(frames, mask, minimum):
    """Per-block recurrence, not pixel area. Larger near players need two pixels."""
    pixels = frames[:,mask]
    lum = pixels[:,:,0].astype(np.int16)
    base = np.median(lum[:BLOCK*CALIBRATION],axis=0).astype(np.int16)
    # Keep bright moving foreground. Static lines, shadows and stationary
    # advertisements cannot supply the two signatures.
    moving = lum-base>=26
    moving[1:] &= np.abs(np.diff(lum,axis=0))>10
    moving[0] = False
    frame, pixel = np.nonzero(moving)
    uv = pixels[frame,pixel,1:].astype(np.int16)
    hits = np.zeros((len(frames),1024),np.int16)
    # Overlap 16-unit U,V bins by half their width for compression tolerance.
    for du in (-4,4):
        for dv in (-4,4):
            u,v = ((uv+[du,dv])//8).T
            index = u*32+v
            valid = (u>=0)&(u<32)&(v>=0)&(v<32)
            np.add.at(hits,(frame[valid],index[valid]),1)
    presence = (hits>=minimum).reshape(-1,BLOCK,1024).mean(axis=1)
    # A flashing but fixed foreground object does not move across the court.
    fit = frame < BLOCK*CALIBRATION
    return presence, (uv[fit], frame[fit], np.nonzero(mask)[1][pixel[fit]])


def _travels(marker, samples):
    uv, frame, x = samples
    centre = np.array(divmod(int(marker),32))*8+4
    dx = uv-centre
    visible = ((dx>=-8)&(dx<8)).all(axis=1)
    hits = np.bincount(frame[visible])
    sx = np.bincount(frame[visible], weights=x[visible])
    positions = sx[hits>0]/hits[hits>0]
    return len(positions)>=12 and np.ptp(np.percentile(positions,[10,90]))>=6


def analyse(mini,cuts,hz):
    if (mini.ndim!=4 or mini.shape[1:]!=(90,160,3) or mini.dtype!=np.uint8
            or not 15<=hz<=60):
        raise ValueError('expected masked PLAI miniatures and native frame rate')
    blocks = len(mini)//(BLOCK*3)
    result = dict(method='masked-foreground-palette-v1', fixedEndsLikely=False,
                  switchLikely=False, confidence=0., testedBlocks=0,
                  stableBlocks=0, reversedBlocks=0, uncertainBlocks=0,
                  teamMappingVerified=False, scoreEligible=False)
    if any(c!=0 for c in cuts):
        return dict(result,reason='camera_cut')
    if blocks<CALIBRATION+8:
        return dict(result,reason='short_recording')
    frames = mini[:blocks*BLOCK*3:3]
    y,x = np.indices((90,160))
    sy,sx = projection()
    # Exclude both masked regions, their mixed border pixels and the net.
    court = ((abs(x-80)<21+.38*y) & ((sx>=56)|(sy>=26)) & ((sx<104)|(sy>=14)))
    near, near_samples = _presence(frames,court & (y>=46) & (y<78),2)
    far, far_samples = _presence(frames,court & (y>=24) & (y<39),1)
    contrast = (near-far)[:CALIBRATION]
    delta = contrast.mean(axis=0)
    a,b = int(delta.argmax()),int(delta.argmin())
    separation = np.linalg.norm(np.subtract(divmod(a,32),divmod(b,32)))
    if (min(delta[a],-delta[b])<.25 or separation<2 or
            (contrast[:,a]>.1).sum()<3 or (contrast[:,b]<-.1).sum()<3 or
            not _travels(a,near_samples) or not _travels(b,far_samples)):
        return dict(result,reason='indistinct_foreground')
    n,f = near[CALIBRATION:],far[CALIBRATION:]

    def supports(left,right):
        return ((n[:,left]-f[:,left]>.13) & (f[:,right]-n[:,right]>.13)
                & (n[:,left]>.23) & (f[:,right]>.23))

    same, reverse = supports(a,b),supports(b,a)
    unknown = ~(same|reverse)
    longest = np.diff(np.flatnonzero(np.r_[True,~unknown,True])).max()-1
    consistent = all(q.mean()>=.5 for q in np.array_split(same,4))
    fixed = bool(consistent and same.mean()>=.7 and not reverse.any())
    switched = bool(np.any(reverse[:-1]&reverse[1:]))
    return dict(result, fixedEndsLikely=fixed, switchLikely=switched,
                confidence=round(float(same.mean()),4), testedBlocks=len(same),
                stableBlocks=int(same.sum()), reversedBlocks=int(reverse.sum()),
                uncertainBlocks=int(unknown.sum()), longestUnclearRun=int(longest),
                reason='stable_palette' if fixed else 'reversed_palette' if switched else 'mixed_evidence')
