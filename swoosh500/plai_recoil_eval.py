"""Evaluate sealed synthetic forecasts. This module never runs a detector."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .plai_rig_eval import _sealed, _unique_links, assess, TOLERANCE

CONTACT = dict(uncleared_net='net', glass_before_floor='glass', side_before_floor='side_wall')


def evaluate(events, sha, reference):
    predictions = _sealed(events, sha)
    truth = json.loads(reference.read_bytes())
    labels = truth['labels']
    if any('play' not in r or 'seed' not in r for r in labels):
        raise ValueError('Expected synthetic reference with contact labels')
    stats = assess(predictions, truth)
    links = _unique_links(labels, predictions, TOLERANCE)
    counts = Counter(r['play'] for r in labels if r['kind'] == 'point')
    predicted = Counter(CONTACT[p['evidence']] for p in predictions if p['evidence'] in CONTACT)
    correct = Counter()
    for i, j in links.items():
        r, p = labels[i], predictions[j]
        if (r['kind'] == 'point' and r['side'] == p['side']
                and r['play'] == CONTACT.get(p['evidence'])):
            correct[r['play']] += 1
    contacts = {k: dict(known=counts[k], proposed=predicted[k], correct=correct[k])
                for k in CONTACT.values()}
    return dict(simulated=True, scoreEligible=False, forecastSha256=sha,
                firstSeed=labels[0]['seed'], contacts=contacts, **stats)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('events', type=Path)
    cli.add_argument('sha')
    cli.add_argument('reference', type=Path)
    print(json.dumps(evaluate(**vars(cli.parse_args())), indent=2))
