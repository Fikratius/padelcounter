"""Train on FinalF, then run the selected model separately on FinalM.
PadelTracker100 v2, Bada-Nerín et al., DOI 10.5281/zenodo.17020011 (CC BY 4.0).
"""
import argparse
import hashlib
import json
from pathlib import Path

import av
import numpy as np
import torch
from torch import nn

from ..train import HISTORY, STEPS, SHA, source, predict, dump, sha


DIR = Path(__file__).parent
BASE = DIR.parent / 'search.json'
BASE_SHA = 'd4a1ade4946408a7cffbbfe998d192e500cca1efeebbdbf0bdb03080997276b5'
TRAIN = [(0, 3000), (14900, 17900), (29600, 32600)]
VAL = [(36747, 40747)]
TEST = [(0, 53953)]
VIDEO_SHA = {'F': 'ae0df5e0c3852d087f2972087198d1170f63b48edd3f2e92e5c917d9b66b93ad',
             'M': '1ec35c94ce13ad7f1a53fb75e303973500bb86a3c515b35c31d142590f096caa'}
SEED = 4671
GAP = 3
R = 48
GRID = R // 2
SCHEMA = 'swoosh-broadcast-roi-v1'


def history(xy, start, stop):
    """Eight labelled inputs, skip two frames, require a target at +3 for evaluation only."""
    if not 0 <= start < stop <= len(xy):
        raise ValueError('invalid interval')
    t = np.arange(start + HISTORY - 1, stop - GAP)
    x = xy[t[:, None] + np.arange(1-HISTORY, 1)]
    valid = np.isfinite(x).all((1, 2)) & np.isfinite(xy[t + GAP]).all(1)
    return x[valid], t[valid] + GAP


def proposals(x):
    if sha(BASE) != BASE_SHA:
        raise ValueError('changed search weights')
    return predict(json.loads(BASE.read_text()), x)[:, STEPS.index(GAP)]


def crop(frame, origin):
    """Copy an even-aligned YUV420 patch with 2x2 luma pooling and neutral padding."""
    if (frame.width, frame.height, frame.format.name) != (1920, 1080, 'yuv420p'):
        raise ValueError('expected 1920x1080 yuv420p')
    x, y = map(int, origin)
    if x % 2 or y % 2:
        raise ValueError('unaligned chroma')
    x0, y0, x1, y1 = max(0, x), max(0, y), min(x+2*R, 1920), min(y+2*R, 1080)
    patch = np.full((R, R, 3), 128, np.uint8)
    if x0 >= x1 or y0 >= y1:
        return patch
    view = patch[(y0-y)//2:(y1-y)//2, (x0-x)//2:(x1-x)//2]
    for i, plane in enumerate(frame.planes):
        arr = np.frombuffer(plane, np.uint8).reshape(-1, plane.line_size)
        if i == 0:
            cut = arr[y0:y1, x0:x1]
            pooled = cut.reshape(view.shape[0], 2, view.shape[1], 2).sum((1, 3), dtype=np.uint16)
            view[:, :, i] = (pooled + 2) // 4
        else:
            view[:, :, i] = arr[y0//2:y1//2, x0//2:x1//2]
    return patch


def patches(video, length, frame_ids, origins):
    """Decode in display order. Both crops use the same history-only proposal."""
    first, last = int(frame_ids[0])-GAP, int(frame_ids[-1])
    by_frame = {int(k): i for i, k in enumerate(frame_ids)}
    out = np.empty((len(frame_ids), R, R, 6), np.uint8)
    with av.open(str(video)) as f:
        stream, = f.streams.video
        if (stream.average_rate, stream.start_time, stream.frames) != (30, 0, length):
            raise ValueError('stream/labels mismatch')
        stream.codec_context.thread_count = 4
        stream.codec_context.thread_type = 'AUTO'
        f.seek(int(first / (30*stream.time_base)), stream=stream)
        expected = first
        for frame in f.decode(stream):
            ts = frame.pts * frame.time_base * 30
            if ts < first:
                continue
            if ts != expected or frame.is_corrupt:
                raise ValueError('broken video timeline')
            if expected in by_frame:
                i = by_frame[expected]
                out[i, :, :, :3] = crop(frame, origins[i])
            if expected + GAP in by_frame:
                i = by_frame[expected + GAP]
                out[i, :, :, 3:] = crop(frame, origins[i])
            if expected == last:
                return out
            expected += 1
    raise ValueError('short video')


def dataset(video, xy, intervals):
    pieces = []
    for start, stop in intervals:
        x, ids = history(xy, start, stop)
        if not len(ids):
            raise ValueError('no labelled samples')
        hint = proposals(x)
        origins = (np.rint(hint / 2).astype('i') * 2) - R
        pixels = patches(video, len(xy), ids, origins)
        pieces.append((pixels, hint, origins, xy[ids], ids))
        print(start, stop, len(ids), 'windows', flush=True)
    pixels, hint, origins, truth, ids = pieces[0] if len(pieces) == 1 else map(np.concatenate, zip(*pieces))
    valid = np.all((hint >= 0) & (hint < [1920, 1080]), axis=1)
    return dict(patches=torch.from_numpy(pixels), valid=valid, hint=hint, origins=origins,
                truth=truth, ids=ids)


def bins(relative):
    """One 4x4 cell or an outside-ROI label."""
    inside = ((relative >= 0) & (relative < 2*R)).all(1)
    xy = (relative // 4).astype('int64')
    return np.where(inside, xy[:, 1] * GRID + xy[:, 0], GRID**2)


class Refiner(nn.Module):
    """Small 6-channel CNN. The final logit is an outside-ROI class."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(6, 12, 4, stride=2, padding=1), nn.ReLU(),
                                 nn.Conv2d(12, 16, 3, padding=1), nn.ReLU(),
                                 nn.Conv2d(16, 12, 3, padding=1), nn.ReLU(), nn.Conv2d(12, 1, 1))
        axis = (torch.arange(GRID)*4 + 2. - R) ** 2
        self.register_buffer('bias', -2. * torch.log1p((axis[:, None]+axis[None, :]) / 196) - 2.,
                             persistent=False)

    def forward(self, pixels):
        p = (pixels.float() - 128.) / 48.
        inp = torch.cat((p[..., :3], p[..., :3] - p[..., 3:]), dim=-1)
        scores = self.net(inp.permute(0, 3, 1, 2))[:, 0] + self.bias
        return nn.functional.pad(scores.flatten(1), (0, 1))


@torch.no_grad()
def localize(net, pixels):
    """Return local candidate and probability mass in its 3x3 cell neighborhood."""
    probs = torch.cat([net(p).softmax(1) for p in pixels.split(128)])
    mass = nn.functional.avg_pool2d(probs[:, :-1].reshape(-1, 1, GRID, GRID),
                                    3, stride=1, padding=1) * 9
    confidence, idx = mass.flatten(1).max(1)
    offsets = torch.stack([idx % GRID, idx // GRID], 1) * 4 + 2
    return offsets.numpy(), confidence.numpy()


def decision(data, loc, threshold):
    offsets, confidence = loc
    coords = data['origins'] + offsets
    legal = np.all((coords >= 0) & (coords < [1920, 1080]), 1)
    use = (confidence >= threshold) & legal & data['valid']
    return np.where(use[:, None], coords, data['hint']), use


def errors(data, coords):
    return np.where(data['valid'], np.linalg.norm(coords - data['truth'], axis=1), np.inf)


def metrics(data, loc, threshold, mask=None):
    if mask is None:
        mask = np.ones_like(data['valid'])
    refined, used = decision(data, loc, threshold)
    before = errors(data, data['hint'])[mask]
    after = errors(data, refined)[mask]
    def summary(e):
        ok = e[np.isfinite(e)]
        return dict(within10=int((e <= 10).sum()), within25=int((e <= 25).sum()),
                    medianValidPx=round(float(np.median(ok)), 3) if ok.size else None,
                    p90ValidPx=round(float(np.quantile(ok, .9)), 3) if ok.size else None)
    return dict(n=len(before), valid=int(data['valid'][mask].sum()), refined=int(used[mask].sum()),
                prior=summary(before), combined=summary(after),
                gained10=int(((before > 10) & (after <= 10)).sum()),
                lost10=int(((before <= 10) & (after > 10)).sum()))


def disjoint(ids):
    keep = np.zeros(len(ids), dtype=bool)
    last = -1
    for i, t in enumerate(ids):
        if t - GAP - HISTORY + 1 > last:
            keep[i] = True
            last = t
    return keep


def load_model(model):
    if (model.get('schema') != SCHEMA or model.get('scoreEligible') is not False
            or model.get('proposalSha256') != BASE_SHA):
        raise ValueError('unexpected refiner')
    net = Refiner()
    net.load_state_dict({k: torch.tensor(v) for k, v in model['weights'].items()})
    return net.eval()


def fit(xy, video, out, info):
    train = dataset(video, xy, TRAIN)
    val = dataset(video, xy, VAL)
    assert train['ids'][-1] < val['ids'][0] - GAP - HISTORY + 1
    net = Refiner().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=.004)
    targets = torch.from_numpy(bins(train['truth'] - train['origins']))
    indices = torch.from_numpy(np.flatnonzero(train['valid']))
    best, log = -1, []
    for epoch in range(1, 9):
        if epoch == 7:
            opt.param_groups[0]['lr'] = .001
        net.train()
        for ii in indices[torch.randperm(len(indices))].split(128):
            logits = net(train['patches'][ii])
            loss = nn.functional.cross_entropy(logits, targets[ii])
            opt.zero_grad()
            loss.backward()
            opt.step()
        loc = localize(net.eval(), val['patches'])
        for threshold in (.1, .3, .5, .7):
            stats = metrics(val, loc, threshold)
            hits = stats['combined']['within10']
            log.append(dict(epoch=epoch, threshold=threshold, hits=hits))
            if hits > best:
                best = hits
                chosen = dict(schema=SCHEMA, scoreEligible=False, proposalSha256=BASE_SHA,
                              source='PadelTracker100 v2, Bada-Nerín et al., CC BY 4.0, doi:10.5281/zenodo.17020011',
                              train='FinalF', epoch=epoch, threshold=threshold,
                              weights={k: v.tolist() for k, v in net.state_dict().items()})
                validation = stats
        print(epoch, validation, flush=True)
    weights = out / 'refiner.json'
    weights.write_text(json.dumps(chosen, separators=(',', ':'), allow_nan=False)+'\n')
    dump(out/'training.json', dict(**info, train=TRAIN, val=VAL,
         windowsTrain=len(indices), eligibleTrain=len(train['ids']), windowsVal=len(val['ids']), selection=log,
         validation=validation, epoch=chosen['epoch'], threshold=chosen['threshold'], weightsSha256=sha(weights)))


def evaluate(xy, video, out, info):
    path = out / 'refiner.json'
    lock = json.loads((out / 'training.json').read_text())
    if lock['weightsSha256'] != sha(path):
        raise ValueError('weights mismatch')
    model = json.loads(path.read_text())
    net = load_model(model)
    test = dataset(video, xy, TEST)
    loc = localize(net, test['patches'])
    threshold = model['threshold']
    stats = metrics(test, loc, threshold)
    print(stats, flush=True)
    # Shift only the visual input, never the proposal, label or valid mask.
    # Evaluation is deterministic and local to each ROI, so reindex its outputs.
    shift = len(test['ids']) // 2
    control = tuple(np.roll(v, shift, axis=0) for v in loc)
    dump(out/'evaluation.json', dict(**info, test=TEST, weightsSha256=sha(path), all=stats,
         firstTarget=int(test['ids'][0]), lastTarget=int(test['ids'][-1]),
         disjoint=metrics(test, loc, threshold, disjoint(test['ids'])),
         shiftedRoiControl=metrics(test, control, threshold), shift=shift,
         byStart={str(a): metrics(test, loc, threshold, test['ids']//10000 == a//10000)
                  for a in range(0, len(xy), 10000)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'test'))
    parser.add_argument('labels', type=Path)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--out', type=Path, default=DIR)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    game = 'F' if args.stage == 'train' else 'M'
    video = args.directory / f'2022_BCN_Final{game}_1.mp4'
    with video.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if digest != VIDEO_SHA[game]:
        raise ValueError('wrong video checksum')
    xy, _ = source(args.labels, game)
    info = dict(game='Final'+game, videoSha256=digest, labelsSha256=SHA, proposalSha256=BASE_SHA,
                av=av.__version__, numpy=np.__version__, torch=torch.__version__, seed=SEED,
                scoreEligible=False, history='eight annotated centres', gapFrames=GAP, overlapping=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (fit if game == 'F' else evaluate)(xy, video, args.out, info)


if __name__ == '__main__':
    main()
