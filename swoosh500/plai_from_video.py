"""End-view diagnostic. One silent 1080p PLAI file, no manual rally boundaries.

The only other input is a fixed spot detector trained on centre locations.
Supports replay from precomputed masked spot packets without the original MP4.
The input is NOT a camera on the device. Never feed these decisions to the
net display. All times refer to decoded frame zero and synthetic availability,
not CPU runtime. This clips the temporal context but is an offline batch job.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from .plai_bounce2d import detect
from .plai_close import observations, motion, endings, assess, FPS, REARM
from .plai_contacts import revise
from .plai_display import Display
from .plai_flash import track, scored
from .plai_reaction import write
from .plai_source_arc import extract

# Quiet test 1.85 s and spot lag .4 s. Contacts depend on at most 1 s
# after anchor plus 23 frames. Do not publish through the end of the file.
DELAY = 2.3


def from_pixels(pixels, floor, count):
    if count < 1 or (pixels and pixels[-1]['readyFrame']>=count):
        raise ValueError('Track outlives the source video')
    a = observations(pixels)
    moving = motion(a)
    last = -float('inf')
    for t in endings(moving):
        if t+DELAY>(count-1)/FPS or t-last<REARM:
            continue
        # Neutral prior. Do not import reactions, players or clocks from
        # the virtual reconstruction, even if they exist on this machine.
        yield assess(t,a,moving,floor,.5,t+DELAY)
        last=t


def ledger(events):
    display = Display(golden=True, change_ends=True)
    for index, event in enumerate(events,1):
        if event['scoreEligible'] is not False:
            raise ValueError('Diagnostic mode only')
        after = display.push(event['availableAt'],event['side'])
        yield dict(seq=index, **event, provisional=after)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as src:
        for chunk in iter(lambda:src.read(1048576),b''):
            h.update(chunk)
    return h.hexdigest()


def run(input_path, model, out, *, precomputed=False):
    out.mkdir(exist_ok=False,parents=True)
    packets = input_path if precomputed else out/'spots.txt'
    if not precomputed:
        with tempfile.TemporaryDirectory() as folder:
            exe = Path(folder)/'flash'
            subprocess.run(['g++','-std=c++17','-O3',str(Path(__file__).with_name('plai_flash.cpp')),
                            '-o',str(exe)],check=True)
            extract(input_path,exe,packets)
    # Floor and event hypotheses can never become detector inputs.
    with packets.open() as f:
        count = sum(1 for _ in f)
    with packets.open() as f:
        pixels = list(track(scored(json.loads(model.read_text()),f)))
    floor = list(detect(pixels,clock_frames=count))
    anchors = list(from_pixels(pixels,floor,count))
    proposals = list(revise(anchors,pixels,floor))
    states = list(ledger(proposals))
    payload = {'track':pixels,'bounces':floor,'anchors':anchors,'events':proposals,'ledger':states}
    seal = {}
    for key,rows in payload.items():
        file = out/(key+'.jsonl')
        write(file,rows)
        seal[file.name] = digest(file)
    summary = dict(source='precomputed' if precomputed else 'video',frames=count,
                   audioUsed=False,scoreEligible=False,scoreCertified=False,
                   physicalCapture=False,role='end_view_only',inputSha256=digest(input_path),
                   modelSha256=digest(model),packetsSha256=digest(packets),outputs=seal,
                   calls=len(proposals),estimates=len(pixels),possibleBounces=len(floor),
                   last=states[-1]['provisional'] if states else None)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('input_path','model','out'):
        p.add_argument(name,type=Path)
    p.add_argument('--precomputed',action='store_true',help='Reuse silent masked spot file')
    print(json.dumps(run(**vars(p.parse_args())),indent=2))
