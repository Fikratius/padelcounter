"""Fail-closed admission of reviewed reconstructed patches to training only."""
import argparse
import hashlib
import json
from pathlib import Path


def admit(folder, review, registry):
    m=json.loads((folder/'manifest.json').read_text())
    r=json.loads(review.read_text())
    splits=json.loads(registry.read_text())
    digest=hashlib.sha256((folder/'candidates.npz').read_bytes()).hexdigest()
    if digest!=m['sha256'] or digest!=r.get('dataset_sha256'):
        raise ValueError('review does not match dataset')
    if splits.get(m['match_id'])!='train' or r.get('match_id')!=m['match_id']:
        raise ValueError('match not registered as training-only')
    if r.get('independent_review') is not True or r.get('approved') is not True:
        raise ValueError('independent review required')
    if min(m['positives'],m['negatives'])<1:
        raise ValueError('both classes required')
    m.update(trainingEligible=True,split='train',review_sha256=hashlib.sha256(review.read_bytes()).hexdigest(),registry_sha256=hashlib.sha256(registry.read_bytes()).hexdigest())
    tmp=folder/'manifest.tmp';tmp.write_text(json.dumps(m,indent=2));tmp.replace(folder/'manifest.json')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('folder','review','registry'):p.add_argument(key,type=Path)
    admit(**vars(p.parse_args()))
