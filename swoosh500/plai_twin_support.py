"""Replay the *same* sealed PLAI 219 camera tracks with past-only support."""
import argparse
import json
from pathlib import Path

from benchmark.plai_blind.replay import sha, save
from benchmark.twin.track_support import filtered
from .plai_twin_full import score
from .plai_silent import PINS, TEST


def rerun(original, dest):
    pins = json.loads((original/'sealed.json').read_text())
    files = ['feet.json','provenance.json','tracks.jsonl',
             *('pixels/'+f for f in ('C1.mp4','C2.mp4','C3.mp4','C4.mp4','clock.json','video.json'))]
    for f in files:
        if sha(original/f) != pins[f]:
            raise ValueError('changed original')
    provenance = json.loads((original/'provenance.json').read_text())
    if provenance['source'] != PINS[TEST][0] or provenance['audioUsed'] is not False:
        raise ValueError('unexpected source')
    tracks = filtered(json.loads((original/'tracks.jsonl').read_text()),
                      json.loads((original/'pixels/video.json').read_text()))
    dest.mkdir(exist_ok=False,mode=0o700)
    (dest/'pixels').mkdir()
    for f in files:
        if f.startswith('pixels/') or f=='feet.json':
            (dest/f).hardlink_to(original/f)
    save(dict(provenance,supportFilter=tracks['supportFilter'],parent=pins['tracks.jsonl']),
         dest/'provenance.json')
    save(tracks,dest/'tracks.jsonl')
    score(dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('original','dest'):
        parser.add_argument(field,type=Path)
    args = parser.parse_args()
    rerun(args.original, args.dest)
