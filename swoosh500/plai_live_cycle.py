"""Private CPU training and sealed chronological replay for the Kaggle cycle."""
import json
from pathlib import Path
import sys

from benchmark.plai_blind.replay import save, sha
from .plai_live import replay
from .plai_live_fit import SOURCES, prepare, train, vectors
from .plai_optics import observations
from .plai_silent import PINS, TEST, archived


def checked(video, source):
    if sha(video) != PINS[source][0]:
        raise ValueError('unexpected video bytes')
    return video


def subset(video, labels, neural):
    # Keep negative examples within the same 8 s neighbourhood in every run.
    # Only training can stop early. Include enough context for peak confirmation.
    stop = max(row['t'] for row in labels)+12
    for row in observations(video, neural=neural):
        yield row
        if row[0] > stop:
            return


def run(inputs, annotations, output, *, neural=True):
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    parts = {}
    for source in SOURCES:
        video = checked(archived(inputs, source), source)
        labels = json.loads((annotations/(source+'.json')).read_text())
        parts[source] = prepare(vectors(subset(video, labels, neural)), labels)
        print('LIVE TRAIN', source, len(labels), flush=True)
    model = train(parts, neural=neural)
    weights = output/'weights.json'
    frozen = save(model, weights)
    print('LIVE FROZEN', frozen, flush=True)
    video = checked(archived(inputs, TEST), TEST)
    path = output/'proposals.jsonl'
    count = awarded = 0
    last = None
    def stream():
        nonlocal last
        for row in observations(video, neural=neural):
            last = float(row[0])
            yield row
    with path.open('x') as f:
        for event in replay(stream(), model):
            f.write(json.dumps(event, allow_nan=False)+'\n')
            count += 1
            awarded += int(event['score']['awarded'])
    if last is None or abs(last-PINS[TEST][1]) > .3 or sha(weights) != frozen:
        raise ValueError('truncated evaluation or changed model')
    summary = dict(modelSha256=frozen, forecastSha256=sha(path), proposals=count, awarded=awarded,
                   lastObservation=last, training=model['folds'], audioUsed=False,
                   overlayMasked=True, wallMasked=True, scoreCertified=False, promoted=False)
    save(summary, output/'live.json')
    print('LIVE SEALED', summary['forecastSha256'], count, awarded, flush=True)
    return summary


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
