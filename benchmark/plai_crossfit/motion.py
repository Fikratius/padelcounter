"""Forecast the fraction of next-second frames with motion on both court halves."""
from io import BytesIO
import hashlib
import os

import numpy as np

from benchmark.plai_blind.replay import H, W, HZ, frames, probe, projection, sha
from benchmark.plai_input.intake import private_path

# Fixed before extraction. Seconds from the archived PLAI catalog, not model inputs.
TRAIN_SECONDS, TEST_SECONDS = 2443.769, 2781.503
HISTORY = 2 * HZ
GATES = np.array([18, 9])
VERSION = 'plai-motion-ridge-v1'


def counts(stream):
    """Same luma differences and cut guard as plai_blind. No score, audio or pose."""
    sy, sx = projection()
    y, x = np.indices((H, W))
    court = (abs(x-80) < (y*.43+23)) & (y >= 19) & (y < 78)
    near, far = court & (y >= 43), court & (y < 43)
    previous = None
    result = []
    for source in stream:
        current = source[sy, sx, 0].astype(np.int16)
        if previous is not None:
            moved = np.abs(current-previous) > 22
            if moved[court].mean() > .36:
                result.append((np.nan, np.nan))
            else:
                result.append((moved[near].sum(), moved[far].sum()))
        previous = current
    return np.asarray(result, dtype=float)


def extract(path, seconds, expected_sha, skip=0, exclude=None):
    path = private_path(path)
    if not path.is_file() or path.suffix.lower() != '.mp4':
        raise ValueError('private MP4 required')
    digest = sha(path)
    if digest == exclude or (expected_sha is not None and digest != expected_sha):
        raise ValueError('duplicate or unexpected source')
    duration, _ = probe(path)
    if abs(duration-seconds) > 2:
        raise ValueError('duration outside fixed recording split')
    motion = counts(frames(path))
    if abs(len(motion)+1 - duration*HZ) > 1.5 or sha(path) != digest:
        raise ValueError('incomplete decode or changed input')
    return motion[skip*HZ:], digest


def active(power):
    return (power >= GATES).all(axis=-1)


def features(history):
    """Batch of 12 consecutive [near, far] counts ending at the decision instant."""
    history = np.asarray(history, dtype=float)
    if (history.ndim != 3 or history.shape[1:] != (HISTORY, 2)
            or not np.isfinite(history).all() or (history < 0).any()):
        raise ValueError('expected two seconds of valid motion differences')
    bins = history.reshape(len(history), 4, HZ//2, 2)
    strengths = np.log1p(bins/GATES).mean(axis=2)
    return np.column_stack((strengths.reshape(len(history), 8), active(bins).mean(axis=2)))


def examples(motion):
    # One target per second. Exclude any window crossing a cut, including its target.
    indices = np.arange(0, len(motion)-HISTORY-HZ+1, HZ)
    windows = motion[indices[:, None] + np.arange(HISTORY+HZ)]
    windows = windows[np.isfinite(windows).all(axis=(1, 2))]
    if len(windows) < 60:
        raise ValueError('insufficient uninterrupted samples')
    history = windows[:, :HISTORY]
    target = active(windows[:, HISTORY:]).mean(axis=1)
    return history, target, int(len(indices)-len(windows))


def fit(history, target):
    x = features(history)
    if np.ptp(target) == 0:
        raise ValueError('no train target variation')
    center, scale = x.mean(axis=0), np.maximum(x.std(axis=0), .01)
    z = (x-center)/scale
    # Fixed L2 penalty on standardized features. Unpenalized intercept.
    beta = np.linalg.solve(z.T @ z + 10*np.eye(z.shape[1]), z.T @ (target-target.mean()))
    out = BytesIO()
    np.savez_compressed(out, version=VERSION, center=center, scale=scale,
                        beta=beta, intercept=target.mean())
    return out.getvalue()


def forecast(weights, history):
    """Predict from model bytes and N x 12 x 2 motion counts. No target or fitting."""
    with np.load(BytesIO(weights), allow_pickle=False) as model:
        if model['version'].item() != VERSION:
            raise ValueError('wrong model version')
        z = (features(history)-model['center'])/model['scale']
        return np.clip(model['intercept'] + z @ model['beta'], 0, 1)


def metrics(target, predicted):
    delta = predicted-target
    return dict(mae=float(np.abs(delta).mean()), mse=float(np.mean(delta**2)))


def evaluate(weights, motion):
    history, target, rejected = examples(motion)
    if np.ptp(target) == 0:
        raise ValueError('no validation target variation')
    predicted = forecast(weights, history)
    last = active(history[:, -HZ:]).mean(axis=1)
    with np.load(BytesIO(weights), allow_pickle=False) as model:
        constant = model['intercept'].item()
    # Diagnostic only. Would a short quiet spell be followed by renewed movement?
    gap = (last == 0) & active(history[:, :HZ]).any(axis=1)
    flagged = gap & (predicted >= .25)
    resumed = target >= .25
    return dict(windows=len(target), excludedAtCuts=rejected,
                motionFraction=float(target.mean()), ridge=metrics(target, predicted),
                persistence=metrics(target, last), trainMean=metrics(target, constant),
                quietGaps=dict(total=int(gap.sum()), resumed=int((gap & resumed).sum()),
                               flagged=int(flagged.sum()), correct=int((flagged & resumed).sum())))


def run(train, test, *, authorized, train_sha256=None, test_sha256=None, weights=None):
    if authorized is not True:
        raise ValueError('processing and training authorization required')
    if weights is not None:
        weights = private_path(weights)
        if weights.suffix != '.npz' or weights.exists():
            raise ValueError('use a new private .npz path')
    train_motion, digest = extract(train, TRAIN_SECONDS, train_sha256, skip=60)
    history, target, rejected = examples(train_motion)
    frozen = fit(history, target)
    fingerprint = hashlib.sha256(frozen).hexdigest()
    # No test pixels or validation statistics accessed before this point.
    test_motion, _ = extract(test, TEST_SECONDS, test_sha256, exclude=digest)
    report = evaluate(frozen, test_motion)
    if weights is not None:
        with os.fdopen(os.open(weights, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), 'wb') as f:
            f.write(frozen)
    return dict(schema=VERSION, modelSha256=fingerprint, trainWindows=len(target),
                trainExcludedAtCuts=rejected, validation=report,
                bothSourceHashesChecked=train_sha256 is not None and test_sha256 is not None,
                scoreEligible=False, independentGroundTruth=False, diagnosticOnly=True)
