"""Install the known, procedural twin fixture for an offline review demo only."""
import argparse
import contextlib
from pathlib import Path
import tempfile

from . import clips, reviews, screen, worker

# Explicit allowlist prevents accidentally marking an arbitrary recording as shareable.
TWIN_SHA = '3c1caef32a62dbec5a9bdc14a31d81a3bfda9edfc55654fc568e479954598459'


def prepare(root, file):
    if worker.digest(file) != TWIN_SHA:
        raise ValueError('only the synthetic twin-v1/e010401/C1 fixture is supported')
    with contextlib.closing(worker.init(root)) as db:
        worker.seed_plai(db)
        meta = screen.probe(file)
        with tempfile.TemporaryDirectory(dir=root/'scratch') as tmp:
            clip = Path(tmp)/'demo.mp4'
            pts, tb, times = clips._encode(file, clip, meta, 0, meta['duration_s'])
            if len(pts) != 150:
                raise ValueError('unexpected fixture')
            clip.replace(root/'media'/clip.name)
        return reviews.add_task(db, dict(
            match_id='synthetic-10401', source_id='demo-twin', episode_id='net-c1',
            clip_path='demo.mp4', time_base=tb, pts=pts, media_times=times,
            reference_frame=122, context=[79,149], question='net', whole_rally=False,
            public=True, masked=True, training=False, model_version='synthetic-demo'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('fixture', type=Path)
    args = parser.parse_args()
    print('Synthetic review at /?id=' + prepare(args.root, args.fixture))


if __name__ == '__main__':
    main()
