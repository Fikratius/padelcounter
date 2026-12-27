"""Rotate one approved PLAI candidate per day. No automatic training labels."""
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from .plai_screening import VK, YTDLP, numeric_state, silent_copy

SOURCE = '-227334855_456244079'


def selected(catalog, day):
    # The first 14 catalogue entries include the original experiment, test
    # and reserve sets. Only the remaining public playlist IDs rotate here.
    items = catalog[14:]
    if (SOURCE not in items or len(set(catalog)) != len(catalog) or
            any(not (i.startswith('-227334855_') and i[11:].isdigit() and len(i)==20) for i in items)):
        raise ValueError('unexpected PLAI catalogue')
    return items[(items.index(SOURCE)+day)%len(items)]


def receive(path, source):
    """Record byte progress only. Do not print signed URLs or media metadata."""
    with subprocess.Popen([*YTDLP,'--max-filesize','1800M','-f','url1080',
                           '-o',str(path),VK+source],stdin=subprocess.DEVNULL,
                          stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL) as proc:
        started = last_progress = time.monotonic()
        largest = 0
        try:
            while True:
                try:
                    return proc.wait(30) == 0 and path.is_file()
                except subprocess.TimeoutExpired:
                    try:
                        size = max([p.stat().st_size for p in path.parent.glob('source.mp4*')]+[0])
                    except FileNotFoundError:
                        continue
                    elapsed = time.monotonic()-started
                    print('Received MiB',round(size/2**20,1),'elapsed',round(elapsed),flush=True)
                    if size>largest:
                        largest,last_progress=size,time.monotonic()
                    if elapsed>=1200 or time.monotonic()-last_progress>=150:
                        return False
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def inspect(path):
    import av
    import numpy as np
    seen = []
    with av.open(str(path),format='mov',options={'protocol_whitelist':'file'}) as video:
        stream = video.streams.video[0]
        if len(video.streams)!=1 or (stream.width,stream.height)!=(1920,1080):
            raise ValueError('unexpected stream or geometry')
        duration = float(stream.duration*stream.time_base)
        if not 750<=duration<=12000:
            raise ValueError('unexpected duration')
        for part in range(1,31):
            video.seek(int(duration*part/31/stream.time_base),stream=stream)
            frame = next(video.decode(stream),None)
            if frame is None:
                continue
            raw = frame.to_ndarray(format='gray')
            state = numeric_state(raw[40:136,360:544])
            if state is not None and all(np.count_nonzero(state != prev)>140 for prev in seen):
                seen.append(state)
    with path.open('rb') as f:
        digest = hashlib.file_digest(f,'sha256').hexdigest()
    return dict(seconds=duration,distinctStates=len(seen),videoSha256=digest)


def review_samples(path, seconds, movie):
    """Write three masked excerpts and a source PTS for each output frame."""
    import av
    import cv2
    from benchmark.source_vision.plai_visual import hide

    cv2.setNumThreads(1)
    clips = []
    if movie.exists():
        raise FileExistsError(movie)
    with av.open(str(path), format='mov', options={'protocol_whitelist':'file'}) as video, \
            av.open(str(movie), 'w', format='mp4') as out:
        stream = video.streams.video[0]
        stream.codec_context.thread_count = 2
        writer = out.add_stream('libx264', rate=8)
        writer.width, writer.height, writer.pix_fmt = 960, 540, 'yuv420p'
        writer.options = {'crf': '17', 'preset': 'veryfast', 'threads': '2'}
        count = 0
        # Independent of score changes. Each excerpt starts with a seek.
        for offset in (.20, .48, .76):
            start = int(offset * seconds)
            video.seek(int(start/stream.time_base), stream=stream)
            due = start
            pts = []
            clips.append(dict(start=start, firstFrame=count, ptsMs=pts))
            for frame in video.decode(stream):
                if frame.time is None or frame.time < due:
                    continue
                if frame.time >= start + 60:
                    break
                image = frame.to_ndarray(format='bgr24')
                hide(image, 0)
                sample = cv2.resize(image, (960,540), interpolation=cv2.INTER_AREA)
                masked = av.VideoFrame.from_ndarray(sample, format='bgr24')
                masked.pts = count
                for packet in writer.encode(masked):
                    out.mux(packet)
                pts.append(round(frame.time * 1000))
                count += 1
                due += .125
            if len(pts) != 480 or any(b-a > 250 for a,b in zip(pts, pts[1:])):
                raise ValueError('incomplete excerpt')
        for packet in writer.encode():
            out.mux(packet)
    return clips


def main(root, catalog):
    day = (datetime.now(timezone(timedelta(hours=4))).date()-date(2026,12,27)).days
    source = selected(catalog,day)
    print('PLAI review source',source,'day',day,flush=True)
    report = dict(source=source,training=False,audioUsed=False,downloaded=False,
                  automaticLabels=False,day=day)
    with tempfile.TemporaryDirectory() as tmp:
        raw,video = (Path(tmp)/name for name in ('source.mp4','silent.mp4'))
        if receive(raw,source):
            silent_copy(raw,video)
            report.update(inspect(video),downloaded=True)
            # Use the same job's download only. No permanent copy of the raw
            # material or use of the score as an input to the scorer.
            movie = Path(tmp)/'review.mp4'
            report['clips'] = review_samples(video, report['seconds'], movie)
            report['maskedSamples'] = sum(len(row['ptsMs']) for row in report['clips'])
            import shutil
            with movie.open('rb') as src, (root/('court'+source+'.mp4')).open('xb') as out:
                shutil.copyfileobj(src, out)
    print({k:v for k,v in report.items() if k != 'clips'}, flush=True)
    with (root/'intake.json').open('x') as f:
        json.dump(report,f,allow_nan=False)


def notebook():
    # Build a self-contained private CPU notebook without any credentials.
    root = Path(__file__).resolve().parents[1]
    catalog = json.loads((root/'swoosh500/kaggle/plai-ten-v2/catalog.json').read_text())
    selected(catalog,0)
    files = ['swoosh500/plai_screening.py','swoosh500/plai_intake_probe.py',
             'benchmark/source_vision/plai_visual.py']
    code = """# PLAI private review queue. One candidate per Dubai day. CPU only.
import importlib.util, json, os, pathlib, subprocess, sys, tempfile
requirements = ['yt-dlp==2026.12.12']
for module,package in [('av','av==19.1.0'),('cv2','opencv-python-headless')]:
    if importlib.util.find_spec(module) is None: requirements.append(package)
subprocess.run([sys.executable,'-m','pip','install','--only-binary=:all:','--no-cache-dir','--disable-pip-version-check','-q',*requirements],check=True,timeout=180)
"""
    code+='files='+repr({p:(root/p).read_text() for p in files})+'\n'
    code+='catalog='+repr(catalog)+'\n'
    code+="""with tempfile.TemporaryDirectory() as tmp:
    for name,text in files.items():
        p=pathlib.Path(tmp,name)
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(text)
        current=p.parent
        while current!=pathlib.Path(tmp):
            (current/'__init__.py').touch()
            current=current.parent
    runner="from swoosh500.plai_intake_probe import main, Path;main(Path('/kaggle/working'),"+repr(catalog)+")"
    subprocess.run([sys.executable,'-B','-u','-c',runner],cwd=tmp,check=True)
"""
    return dict(cells=[dict(cell_type='code',execution_count=None,metadata={},outputs=[],
                            source=code.splitlines(True))],
                metadata=dict(kernelspec=dict(display_name='Python 3',name='python3',language='python')),
                nbformat=4,nbformat_minor=4)


if __name__=='__main__':
    with Path(sys.argv[1]).open('x') as f:
        json.dump(notebook(),f)
