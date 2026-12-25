"""Offline, experimental PLAI BallNet fine-tuning on exported virtual-camera crops."""
import argparse
import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np
import torch
from torch import nn

V3 = Path(__file__).resolve().parent.parent / 'extended-learning/v3/v3-shadow-ball.pt'
V3_SHA = 'e68c7458dea479caef5825f6c64d651d6746176ece2c9e2ec0a5f5c9308d79c5'
SCHEMA = 'swoosh-twin-ball-v1'
# Prefixes used by the V3 trainer. The Twin renderer uses 50 ticks per second.
PREFIX = {'plai-456242152': 60, 'plai-456242154': 600, 'plai-456242164': 600,
          'plai-456242208': 600, 'plai-456242219': 60, 'plai-456242232': 60}
EVAL = {'plai-456242234', 'plai-456242455'}
RESERVED = {'plai-456242190', 'plai-456242681'}
# Digests recorded in results/six-batch.json. These two evaluation exports
# are frozen. Synthetic fixtures stay explicitly marked through all outputs.
EVAL_SHA = {
    'plai-456242234': 'c89d2a0e7f016241f57c697e600164427f3e3993bc8496075cf535ce29e4bfca',
    'plai-456242455': 'd6159b18823db954af79c6505aa9726864d8f8e50385a8f0f4134d36233984a4',
}
OLD_SHA = {
    # Known original video and candidate archives from the PLAI pilot.
    '0b538471853d0deb6719af6bcadceb0dab3d3cfb4ff6c26aeb32114b69e6c401',
    '022eb7cc719d7317e6c60f1fb391f8c3ba2386678bd83df9b261f185f3f54f47',
    'a0a484c4a73824f20dd381dc0e6784244ce0fb2af331c40ed08cd0f4a769fa35',
    'f031b53cca37d29482eb6af647b9ba7dcde3b733e816d88df2ea84786c4a24e2',
    'c89d2a0e7f016241f57c697e600164427f3e3993bc8496075cf535ce29e4bfca',
    'd6159b18823db954af79c6505aa9726864d8f8e50385a8f0f4134d36233984a4',
    '84e67938f6a9fdba08ea168a26d973a5fe889f346cf8b6a12d0a446fac7b18b8',
    '478b61ab4f7db089662bbb536514ecc2cdf2be7b7e065cddceed73cb353b7015',
    'b30240742a1bea1e05b72091d49b7f19a2d5b66d9c2de68c9da150a9aca1a85b',
    '17e26e12538507c86fbb4378242043b3653f173e3eeb181e6b1230b6544b7c95',
}
FLAGS = dict(experimental=True, scoreEligible=False, productionEligible=False,
             physicalCapture=False, independentGroundTruth=False)


class BallNet(nn.Sequential):
    """Same layers and luma normalization as benchmark/twin/detector.py."""
    def __init__(self):
        super().__init__(
            nn.Conv2d(3, 12, 3, 2, 1), nn.BatchNorm2d(12), nn.ReLU(),
            nn.Conv2d(12, 20, 3, 2, 1), nn.BatchNorm2d(20), nn.ReLU(),
            nn.Conv2d(20, 24, 3, 2, 1), nn.BatchNorm2d(24), nn.ReLU(),
            nn.Flatten(), nn.Linear(96, 1))

    def forward(self, x):
        return super().forward(x.float() / 127.5 - 1).flatten()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def validate_new(meta):
    old = {key.split('-')[-1] for key in set(PREFIX) | RESERVED | EVAL}
    for field in ('match_id', 'group_id'):
        name = meta.get(field)
        require(isinstance(name, str) and re.fullmatch(r'[\w.-]{1,128}', name),
                'missing or invalid ' + field)
        require(not any(code in name for code in old), 'historical PLAI ID is forbidden')
    require(meta.get('split') in ('train', 'validation'), 'explicit train or validation required')
    rights = meta.get('rights')
    require(isinstance(rights, dict) and rights.get('process') is True and
            rights.get('training') is True, 'missing processing or training permission')
    require(isinstance(meta.get('video_sha256'), str) and
            re.fullmatch('[0-9a-f]{64}', meta['video_sha256']), 'missing original video SHA256')
    require(meta['video_sha256'] not in OLD_SHA and meta.get('sha256') not in OLD_SHA,
            'historical export is forbidden')


def read_export(path, extra=False, new_matches=False):
    raw = path.with_name('manifest.json').read_bytes()
    meta = json.loads(raw)
    key = meta['match_id']
    if new_matches:
        validate_new(meta)
    else:
        require(key in PREFIX or (not extra and key in EVAL | RESERVED), 'forbidden source in export')
    if not new_matches and 'split' in meta:
        valid = {'train'} if key in PREFIX else {'val', 'holdout', 'test', 'validation'}
        require(meta['split'] in valid, 'split conflicts with source assignment')
    require(meta.get('source') == 'reconstructed_virtual_pixels' and
            meta.get('physicalCapture') is False and meta.get('independentGroundTruth') is False and
            type(meta.get('trainingEligible')) is bool, 'unexpected label provenance')
    require(meta.get('fps', 50) == 50, 'expected 50 Hz Twin time base')
    start = meta.get('start_frame', 0)
    require(type(start) is int and 0 <= start <= 2**31, 'invalid start_frame')
    if not new_matches and key not in PREFIX:
        require(start == 0, 'evaluation data must start at zero')
    for name in ('positives', 'negatives', 'excluded'):
        require(type(meta[name]) is int and meta[name] >= 0, 'invalid manifest count')
    src_sha = meta.get('video_sha256')
    require(src_sha is None or re.fullmatch('[0-9a-f]{64}', src_sha), 'invalid video digest')
    data = path.read_bytes()
    sha = digest(data)
    require(sha == meta['sha256'], 'candidates.npz SHA256 mismatch')
    if key in EVAL and meta.get('synthetic') is not True:
        require(sha == EVAL_SHA[key], 'modified evaluation export')
    if key in PREFIX:
        require(sha not in EVAL_SHA.values(), 'evaluation export relabelled as training')
    with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
        require(sorted(arrays.files) == ['index', 'patches', 'xy', 'y'], 'unexpected NPZ fields')
        x, y, idx, xy = (arrays[name] for name in ('patches', 'y', 'index', 'xy'))
    n = len(x)
    require(x.dtype == np.uint8 and x.shape == (n, 3, 16, 16), 'invalid patches')
    require(y.dtype == np.uint8 and y.shape == (n,) and np.isin(y, [0, 1]).all(), 'invalid y')
    require(idx.shape == (n,) and idx.dtype.kind in 'iu' and
            (idx >= 0).all() and (idx <= 2**31-1).all(), 'invalid index')
    require(xy.shape == (n, 2) and xy.dtype.kind == 'f' and np.isfinite(xy).all() and
            (xy >= 0).all(), 'invalid xy')
    require(n == meta['positives'] + meta['negatives'] and
            int(y.sum()) == meta['positives'], 'class count mismatch')
    # In original exports, index = 4 * tick + zero-based camera number.
    ticks = idx.astype(np.int64) // 4
    end = start + (int(ticks.max()) + 1 if n else 0)
    group = meta.get('group_id', key)
    require(isinstance(group, str) and group.strip(), 'invalid source group')
    details = dict(match_id=key, sha256=sha, manifestSha256=digest(raw), group=group,
                   trainingEligible=meta['trainingEligible'],
                   startFrame=start, lastCandidateExclusive=end, rows=n,
                   videoSha256=src_sha, synthetic=meta.get('synthetic') is True)
    if new_matches:
        details.update(split=meta['split'], processingAndTrainingPermitted=True)
    return details, x, y, ticks + start


def new_dataset(roots):
    # One candidates.npz per recording, multiple recordings per preassigned match.
    inventory, group_split, ids, hashes = [], {}, set(), set()
    train, evaluation = {}, {}
    crops = {'train': set(), 'validation': set()}
    for root in roots:
        files = sorted(root.rglob('candidates.npz'))
        require(files, 'no candidates.npz found in requested input')
        for path in files:
            row, x, y, _ = read_export(path, new_matches=True)
            key, group, split = row['match_id'], row['group'], row['split']
            require(len(y) > 0, 'empty recording export')
            require(key.casefold() not in ids, 'repeated recording ID')
            ids.add(key.casefold())
            require(group_split.setdefault(group.casefold(), split) == split,
                    'match group crosses splits')
            for sha in (row['sha256'], row['videoSha256']):
                require(sha not in hashes, 'duplicate original or export')
                hashes.add(sha)
            crops[split].update(hashlib.sha256(p.tobytes()).digest() for p in x)
            row['used'] = len(y)
            inventory.append(row)
            destination = train if split == 'train' else evaluation
            destination[key] = (torch.from_numpy(x), torch.from_numpy(y))
    require(train and evaluation, 'separate train and validation groups required')
    require(crops['train'].isdisjoint(crops['validation']), 'identical crop crosses splits')
    require(len({r['synthetic'] for r in inventory}) == 1, 'mixed synthetic and archival exports')
    x, y = (torch.cat([train[k][i] for k in sorted(train)]) for i in (0, 1))
    require(len(torch.unique(y)) == 2, 'training needs both classes')
    require(all(len(torch.unique(v[1])) == 2 for v in evaluation.values()),
            'evaluation source needs both classes')
    info = dict(mode='new-matches', training={k: len(v[1]) for k, v in train.items()},
                trainRows=len(y), positives=int(y.sum()), evaluation=sorted(evaluation),
                synthetic=inventory[0]['synthetic'], groupSplit=group_split,
                inputs=sorted(inventory, key=lambda r: r['match_id']))
    return (x, y), evaluation, info


def dataset(roots, extra_roots=(), reuse=False):
    groups, inventory, owners, videos, starts = {}, [], {}, {}, {}
    for extra, paths in ((False, roots), (True, extra_roots)):
        for root in paths:
            files = sorted(root.rglob('candidates.npz'))
            require(files, 'no candidates.npz found in requested input')
            for path in files:
                row, x, y, ticks = read_export(path, extra)
                key = row['match_id']
                if row['videoSha256']:
                    require(videos.setdefault(key, row['videoSha256']) == row['videoSha256'],
                            'inconsistent source video')
                require(starts.setdefault(row['sha256'], row['startFrame']) == row['startFrame'],
                        'same archive with conflicting offsets')
                for token in (row['sha256'], row['videoSha256'], 'group:' + row['group']):
                    if token:
                        require(owners.setdefault(token, key) == key, 'duplicate data across sources')
                if row in inventory:
                    continue
                inventory.append(row)
                if len(y) and key not in RESERVED:
                    groups.setdefault(key, []).append((row, x, y, ticks))
    require(len({r['synthetic'] for r in inventory}) == 1, 'mixed synthetic and archival exports')
    train, evaluation = {}, {}
    for key, items in sorted(groups.items()):
        # Legacy exports are full prefixes, even when their first detection is late.
        # Prefer the longest prefix by exposure time, never by row count. Overlap
        # between distinct segments requires the exporter to resolve it explicitly.
        items.sort(key=lambda q: (q[0]['startFrame'], -q[0]['lastCandidateExclusive']))
        selected = []
        for item in items:
            row = item[0]
            if selected:
                last = selected[-1][0]
                if row['startFrame'] == last['startFrame']:
                    require(key in PREFIX, 'multiple evaluation exports for one source')
                    require(row['lastCandidateExclusive'] != last['lastCandidateExclusive']
                            or row['sha256'] == last['sha256'], 'ambiguous prefix replacement')
                    continue
                require(row['startFrame'] >= last['lastCandidateExclusive'], 'overlapping segments')
            selected.append(item)
        chunks = []
        for row, x, y, ticks in selected:
            cutoff = PREFIX.get(key, 0) * 50 if not reuse else 0
            keep = ticks >= cutoff
            row['used'] = int(keep.sum())
            if keep.any():
                chunks.append((x[keep], y[keep]))
        if chunks:
            pair = tuple(torch.from_numpy(np.concatenate(z)) for z in zip(*chunks))
            if key in PREFIX:
                train[key] = pair
            else:
                require(len(torch.unique(pair[1])) == 2, 'evaluation source needs both classes')
                evaluation[key] = pair
    require(train, 'no training rows after V3 prefix removal')
    require(evaluation, 'missing evaluation data for 456242234 or 456242455')
    x, y = (torch.cat(z) for z in zip(*train.values()))
    require(len(torch.unique(y)) == 2, 'training needs both classes')
    info = dict(training={k: len(v[1]) for k, v in train.items()}, trainRows=len(y),
                positives=int(y.sum()), evaluation=sorted(evaluation), reusePrefixes=reuse,
                synthetic=any(r['synthetic'] for r in inventory),
                inputs=sorted(inventory, key=lambda r: (r['match_id'], r['manifestSha256'])))
    return (x, y), evaluation, info


@torch.inference_mode()
def evaluate(net, evaluation):
    net.eval()
    results = {}
    for key, (x, y) in evaluation.items():
        prob = torch.cat([net(batch).sigmoid() for batch in x.split(256)])
        require(torch.isfinite(prob).all(), 'nonfinite predictions')
        pred, target = prob >= .5, y.bool()
        tp, fp, fn = (int(m.sum()) for m in (pred & target, pred & ~target, ~pred & target))
        results[key] = dict(n=len(y), tp=tp, fp=fp, fn=fn, tn=len(y)-tp-fp-fn,
                            precision=tp/(tp+fp) if tp+fp else None, recall=tp/(tp+fn),
                            f1=2*tp/(2*tp+fp+fn), brier=float((prob-y).square().mean()))
    return results


def load_weights(path, expected):
    data = path.read_bytes()
    require(digest(data) == expected, 'weight SHA256 mismatch')
    state = torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
    require(state['schema'] == SCHEMA and state['experimental'] is True and
            state['scoreEligible'] is False and state['threshold'] == .5, 'wrong checkpoint type')
    require(all(torch.isfinite(v).all() for v in state['model'].values()), 'invalid model values')
    return state


def save_json(path, payload):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def run(roots, out, *, extra=(), v3=V3, resume=None, epochs=1, reuse=False, check=False,
        new_matches=False, parent_checkpoint=None):
    require(type(epochs) is int and epochs > 0, 'epochs must be positive')
    if new_matches:
        require(not (extra or reuse), 'new matches cannot use legacy prefix options')
        (x, y), evaluation, info = new_dataset(roots)
    else:
        (x, y), evaluation, info = dataset(roots, extra, reuse)
    signature = digest(json.dumps(info, sort_keys=True).encode())
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(502)
    model = BallNet()
    baseline = load_weights(v3, V3_SHA)
    model.load_state_dict(baseline['model'], strict=True)
    original = evaluate(model, evaluation)
    opt = torch.optim.AdamW(model.parameters(), lr=.0001)
    epoch = step = 0
    parent = V3_SHA
    if parent_checkpoint is not None:
        # The cycle controller has already checked both control exports,
        # the per-match cursor and the independent Modal replay of these weights.
        require(not (resume or new_matches or reuse), 'invalid parent mode')
        path, parent = parent_checkpoint
        previous = load_weights(path, parent)
        require(previous.get('v3Sha256') == V3_SHA and previous.get('productionEligible') is False
                and previous.get('synthetic') is info['synthetic']
                and previous.get('datasetSha256') != signature, 'incompatible cycle parent')
        model.load_state_dict(previous['model'], strict=True)
        # Fresh optimizer on a new chunk. Exact resumes below restore its state.
    if resume:
        marker = json.loads((resume / 'latest.json').read_text())
        name = marker['file']
        require(re.fullmatch(r'epoch-[0-9]+\.pt', name), 'invalid checkpoint name')
        parent = marker['sha256']
        state = load_weights(resume / name, parent)
        require(state['datasetSha256'] == signature and state['v3Sha256'] == V3_SHA,
                'cannot resume with different inputs')
        model.load_state_dict(state['model'], strict=True)
        opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        epoch, step = state['epoch'], state['step']
    report = dict(**FLAGS, datasetSha256=signature, data=info, threshold=.5,
                  source='reconstructed_virtual_pixels', synthetic=info['synthetic'],
                  v3Sha256=V3_SHA, parentSha256=parent, baselineV3=original, before=evaluate(model, evaluation),
                  trainingPerformed=False, metric='virtual_candidate_classification')
    if check:
        return report
    require(out is not None, 'missing --out')
    out.mkdir(parents=True, exist_ok=False)
    for _ in range(epochs):
        epoch += 1
        model.train()
        loss_sum = 0.
        for idx in torch.randperm(len(y)).split(128):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.binary_cross_entropy_with_logits(model(x[idx]), y[idx].float())
            require(torch.isfinite(loss), 'nonfinite loss')
            loss.backward()
            opt.step()
            step += 1
            loss_sum += float(loss.detach()) * len(idx)
        after = evaluate(model, evaluation)
        target = out / f'epoch-{epoch:04d}.pt'
        state = dict(**FLAGS, schema=SCHEMA, model=model.state_dict(), threshold=.5,
                     optimizer=opt.state_dict(), rng=torch.get_rng_state(), epoch=epoch,
                     step=step, datasetSha256=signature, v3Sha256=V3_SHA, parentSha256=parent,
                     synthetic=info['synthetic'])
        torch.save(state, target)
        parent = digest(target.read_bytes())
        report.update(after=after, epoch=epoch, step=step, meanTrainingLoss=loss_sum/len(y),
                      trainingPerformed=True, file=target.name, sha256=parent)
        # Publish a new pointer only after a completed epoch. An interrupted
        # write leaves the preceding checkpoint and its marker intact.
        save_json(out / 'latest.json', report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, action='append', required=True)
    p.add_argument('--extra', type=Path, action='append', default=[])
    p.add_argument('--v3', type=Path, default=V3)
    p.add_argument('--resume', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--reuse-prefixes', action='store_true')
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--new-matches', action='store_true',
                   help='use only new recordings with explicit rights, groups and split')
    a = p.parse_args()
    try:
        result = run(a.data, a.out, extra=a.extra, v3=a.v3, resume=a.resume,
                     epochs=a.epochs, reuse=a.reuse_prefixes, check=a.check_only,
                     new_matches=a.new_matches)
    except (ValueError, OSError, KeyError, RuntimeError, TypeError) as exc:
        p.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
