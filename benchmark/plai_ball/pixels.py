"""Stream masked PLAI pixels to the frozen WPT model. No audio or frame files."""
from collections import deque
from math import ceil, isfinite

import numpy as np

from benchmark.plai_blind.replay import WEIGHTS, projection, sha
from benchmark.source_vision.plai_visual import hide

DETECTOR = WEIGHTS.with_name('detector.json')
DETECTOR_SHA = '0db09fd3d01ca1a421cf2095b58939534870818773bbca8fb2a1089877a6c445'
BATCH = 128


def _clock(duration, packets):
    # Last packet may cover less than one frame. 219 has 83,446 video packets
    # over 2781.503033 s. Bound the two returned arrays to the four-hour cohort limit.
    if type(packets) is not int or packets < 2 or not isfinite(duration) or not 1 < duration <= 4*3600:
        raise ValueError('invalid PLAI length')
    rates = (25, 30000/1001, 30, 50, 60000/1001, 60)
    hz = min(rates, key=lambda r: abs(packets-duration*r))
    if abs(packets-duration*hz) > 1.5:
        raise ValueError('unexpected PLAI frame rate')
    # Sample the frame already on screen, including when the rate is fractional.
    samples = np.floor(np.arange(ceil(packets*6/hz))*hz/6).astype(np.int64)
    return hz, samples[samples < packets]


def _planes(frame, cv2):
    if (frame.width, frame.height, frame.format.name) != (1920, 1080, 'yuv420p'):
        raise ValueError('expected native 1080p YUV420')
    result = []
    for i, plane in enumerate(frame.planes):
        # Never mutate decoder reference buffers. Respect padded row strides.
        a = np.frombuffer(plane, np.uint8).reshape(-1,plane.line_size)[:plane.height,:plane.width].copy()
        hide(a, 16 if i == 0 else 128)
        if i == 0:
            a = cv2.resize(a, (960,540), interpolation=cv2.INTER_AREA)
        result.append(a)
    return result


def extract(path, duration, packets):
    """Return native [logit,x,y] candidates, projected 6 Hz YUV, cuts and native Hz."""
    import av
    import cv2
    from benchmark.wpt_rallies import detector, extract as wpt

    hz, samples = _clock(duration, packets)
    if sha(DETECTOR) != DETECTOR_SHA:
        raise ValueError('changed WPT detector')
    cv2.setNumThreads(1)
    detector.torch.set_num_threads(1)
    model = detector.restore(DETECTOR)
    scores = np.empty((packets,wpt.K,3),np.float32)
    mini = np.empty((len(samples),*wpt.SMALL),np.uint8)
    patches = np.empty((BATCH,*wpt.PATCH),np.uint8)
    positions = np.empty((BATCH,wpt.K,2),np.int16)
    delta = np.arange(-wpt.R,wpt.R)
    sy,sx = projection()
    y,x = np.indices(wpt.SMALL[:2])
    court = (abs(x-80)<(y*.43+23)) & (y>=19) & (y<78)
    cutoff = .36*int(court.sum())
    cuts = []
    history = deque(maxlen=3)
    previous = None
    n = j = 0
    with av.open(str(path), format='mov', options={'protocol_whitelist':'file','enable_drefs':'0'}) as video:
        stream = video.streams.video[0]
        stream.codec_context.thread_count = 2
        stream.codec_context.thread_type = 'AUTO'
        for i, frame in enumerate(video.decode(stream)):
            if i >= packets or frame.is_corrupt or frame.pts is None:
                raise ValueError('unexpected, corrupt or untimed frame')
            t = float(frame.pts*frame.time_base)
            if i == 0:
                origin = t
            if (abs(origin)>.25 or abs((t-origin)*hz-i)>1.5
                    or (i and not 0 < (t-last)*hz <= 1.75)):
                raise ValueError('inconsistent PLAI frame clock')
            last = t
            now = _planes(frame,cv2)
            gray = cv2.resize(now[0], (160,90), interpolation=cv2.INTER_AREA)[sy,sx]
            if previous is not None and np.count_nonzero((cv2.absdiff(gray,previous)>22)&court)>cutoff:
                cuts.append(i)
                history.clear()
            previous = gray
            if j < len(samples) and i == samples[j]:
                mini[j,:,:,0] = gray
                for k in (1,2):
                    mini[j,:,:,k] = cv2.resize(now[k], (160,90), interpolation=cv2.INTER_AREA)[sy,sx]
                j += 1
            older = history[0] if history else now
            xs,ys = wpt.candidates(now,older)
            slot = i % BATCH
            positions[slot,:,0],positions[slot,:,1] = xs*2+1,ys*2+1
            yy = ys[:,None,None]+delta[None,:,None]
            xx = xs[:,None,None]+delta[None,None,:]
            patches[slot] = np.stack([a[yy,xx] for a in (*now,*older[:2])],axis=-1)
            history.append(now)
            n = i+1
            if slot+1 == BATCH or n == packets:
                scores[i-slot:n] = detector.detect(model, patches[:slot+1], positions[:slot+1])
    if n != packets or j != len(samples) or not np.isfinite(scores).all():
        raise ValueError('incomplete PLAI extraction')
    return scores, mini, cuts, hz
