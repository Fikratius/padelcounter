"""Rotate the starting slot daily and keep one suitable PLAI sample. No automatic training labels."""
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from .plai_screening import VK, YTDLP, run, silent_copy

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
    with av.open(str(path),format='mov',options={'protocol_whitelist':'file'}) as video:
        stream = video.streams.video[0]
        if len(video.streams)!=1 or (stream.width,stream.height)!=(1920,1080):
            raise ValueError('unexpected stream or geometry')
        duration = float(stream.duration*stream.time_base)
        if not 750<=duration<=12000:
            raise ValueError('unexpected duration')
    with path.open('rb') as f:
        digest = hashlib.file_digest(f,'sha256').hexdigest()
    return dict(seconds=duration,videoSha256=digest)


def review_samples(path, seconds, movie, *, continuous=False):
    """Write one uninterrupted five-minute sample or the legacy three excerpts."""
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
        length = 300 if continuous else 60
        for offset in ((.20,) if continuous else (.20, .48, .76)):
            start = int(offset * seconds)
            video.seek(int(start/stream.time_base), stream=stream)
            due = start
            pts = []
            clips.append(dict(start=start, firstFrame=count, ptsMs=pts))
            for frame in video.decode(stream):
                if frame.time is None or frame.time < due:
                    continue
                if frame.time >= start + length:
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
            if len(pts) != length * 8 or any(not 0 < b-a <= 250 for a,b in zip(pts, pts[1:])):
                raise ValueError('incomplete excerpt')
        for packet in writer.encode():
            out.mux(packet)
    return clips


def eligible(source):
    """Screen durations before fetching video. Never log media URLs."""
    try:
        duration = float(run([*YTDLP, '--skip-download', '--print', 'duration',
                              VK + source], 45, True))
    except (ValueError, OSError, subprocess.SubprocessError):
        return None  # missing metadata is not evidence of a short recording
    return 750 <= duration <= 12000


def main(root, catalog):
    day = (datetime.now(timezone(timedelta(hours=4))).date()-date(2026,12,27)).days
    attempts = []
    report = dict(source=selected(catalog, day), training=False, audioUsed=False,
                  downloaded=False, automaticLabels=False, day=day, attempts=attempts)
    downloads = 0
    # Cap both metadata work and full transfers. No retries of the same ID.
    for step in range(min(8, len(catalog)-14)):
        if downloads >= 2:
            break
        source = selected(catalog, day+step)
        attempt = dict(source=source)
        attempts.append(attempt)
        print('Checking PLAI', source, 'day', day, flush=True)
        if eligible(source) is False:
            attempt['status'] = 'duration'
            continue
        downloads += 1
        with tempfile.TemporaryDirectory() as tmp:
            raw, video, movie = (Path(tmp)/name for name in
                                 ('source.mp4','silent.mp4','review.mp4'))
            if not receive(raw,source):
                attempt['status'] = 'unavailable'
                continue
            try:
                silent_copy(raw,video)
                info = inspect(video)
                clips = review_samples(video, info['seconds'], movie, continuous=True)
            except (ValueError, IndexError, TypeError, OSError) as exc:
                attempt['status'] = 'invalid_media'
                attempt['error'] = type(exc).__name__
                continue
            with movie.open('rb') as src, (root/('court'+source+'.mp4')).open('xb') as out:
                shutil.copyfileobj(src, out)
            attempt['status'] = 'sampled'
            report.update(info, source=source, downloaded=True, clips=clips,
                          maskedSamples=sum(len(row['ptsMs']) for row in clips))
            break
    print({k:v for k,v in report.items() if k != 'clips'}, flush=True)
    with (root/'intake.json').open('x') as f:
        json.dump(report,f,allow_nan=False)


def notebook(*, native_review=None, unseen=None, review_seconds=None, refresh_queue=False, resume=None):
    # Build a self-contained private CPU notebook without any credentials.
    root = Path(__file__).resolve().parents[1]
    catalog = json.loads((root/'swoosh500/kaggle/plai-ten-v2/catalog.json').read_text())
    continuing = resume is not None
    if continuing:
        if unseen is not None or native_review is not None:
            raise ValueError('Resume determines the next recording')
        from .plai_refresh import advance
        unseen, catalog = advance(*resume, catalog)
        refresh_queue = True
    selected(catalog,0)
    files = ['swoosh500/plai_screening.py','swoosh500/plai_intake_probe.py',
             'benchmark/source_vision/plai_visual.py']
    code = """# PLAI private review queue. One masked sample per Dubai day. CPU only.
import importlib.util, json, os, pathlib, subprocess, sys, tempfile
requirements = ['yt-dlp==2026.12.12']
for module,package in [('av','av==19.1.0'),('cv2','opencv-python-headless')]:
    if importlib.util.find_spec(module) is None: requirements.append(package)
subprocess.run([sys.executable,'-m','pip','install','--only-binary=:all:','--no-cache-dir','--disable-pip-version-check','-q',*requirements],check=True,timeout=180)
"""
    runner = "from swoosh500.plai_intake_probe import main, Path;main(Path('/kaggle/working'),"
    ending = ")"
    if refresh_queue and unseen is None:
        raise ValueError('Refresh requires a review queue')
    if unseen is None and review_seconds is not None:
        raise ValueError("Duration requires a review queue")
    if unseen is not None:
        if native_review is not None:
            raise ValueError('Choose a single review mode')
        from .plai_unseen_review import SECONDS, candidates, check_window
        duration = check_window(SECONDS if review_seconds is None else review_seconds)
        after, seen = unseen
        remaining = candidates(catalog, after, seen)
        module = 'plai_unseen_review'
        if refresh_queue:
            if remaining and not continuing:
                raise ValueError('Finish the current queue before refreshing')
            files.append('swoosh500/plai_refresh.py')
            module = 'plai_refresh'
        runner = f"from swoosh500.{module} import run, Path;run(Path('/kaggle/working'),{after!r},{list(seen)!r},"
        ending = f",window_seconds={duration})"
        files.extend(['swoosh500/plai_native_review.py', 'swoosh500/plai_unseen_review.py'])
        code = code.replace("One masked sample per Dubai day.", f"One new masked {duration} s window at 30 Hz.")
    if native_review is not None:
        source, pin = native_review
        runner = f"from swoosh500.plai_native_review import run, Path;run(Path('/kaggle/working'),{source!r},{pin!r},"
        files.append('swoosh500/plai_native_review.py')
        code = code.replace("One masked sample per Dubai day.", "One short recording at 30 Hz.")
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
"""
    code += f"    runner={runner!r}+repr(catalog)+{ending!r}\n"
    code += "    subprocess.run([sys.executable,'-B','-u','-c',runner],cwd=tmp,check=True)\n"
    return dict(cells=[dict(cell_type='code',execution_count=None,metadata={},outputs=[],
                            source=code.splitlines(True))],
                metadata=dict(kernelspec=dict(display_name='Python 3',name='python3',language='python')),
                nbformat=4,nbformat_minor=4)


if __name__=='__main__':
    with Path(sys.argv[1]).open('x') as f:
        json.dump(notebook(),f)
