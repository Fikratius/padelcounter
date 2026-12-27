"""Cross-check frozen proposals against rays absent in the filtered input.

This is a consistency check against weak detector outputs, not ground truth.
Both streams must be aligned views of the same recording.
"""
from collections import defaultdict
import argparse
import json
import numpy as np

if __package__:
    from .plai_twin_gap import HZ, read, anchors, propose
    from .plai_twin_gap_eval import angular
else:
    from plai_twin_gap import HZ, read, anchors, propose
    from plai_twin_gap_eval import angular


def describe(rows):
    chords = [chord for chord,_ in rows]
    distances = [distance for _,distance in rows if distance is not None]
    return dict(withExcludedBearing=len(chords), within10mrad=sum(int(x<.01) for x in chords),
                medianBearingChord=round(float(np.median(chords)),6) if chords else None,
                extraStereo=len(distances), within25cm=sum(int(x<.25) for x in distances),
                medianDistanceM=round(float(np.median(distances)),5) if distances else None)


def compare(filtered,original):
    h, ready, rays, ids = read(filtered)
    rows = list(propose(anchors(rays),rays,ready,h['start'],ids))
    h2, ready2, raw, _ = read(original)
    if h2 != h or len(ready2) != len(ready):
        raise ValueError("Streams do not match")
    stereo = anchors(raw)
    groups = defaultdict(list)
    for row in rows:
        key = row['side'], round((row['t']-h['start'])*HZ)
        extra = {cam:ray for cam,ray in raw.get(key,{}).items() if cam not in rays.get(key,{})}
        if not extra:
            continue
        p = np.array([row[c] for c in 'xyz'])
        distance = np.linalg.norm(p-stereo[key]) if key in stereo else None
        groups[row['provenance']].append((angular(p,extra),distance))
    return dict(proposed=len(rows), checks=describe([r for group in groups.values() for r in group]),
                byType={k:describe(v) for k,v in groups.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('filtered')
    parser.add_argument('unfiltered')
    args = parser.parse_args()
    print(json.dumps(compare(args.filtered,args.unfiltered),indent=2))
