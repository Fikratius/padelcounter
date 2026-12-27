"""Optional private Kaggle intake, independent of either scoring model.

Request sparse, silent frames from direct public PLAI video formats before
fetching any full recording. Keep the video only in the user's private job.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import io
from pathlib import Path
import importlib.util
import tempfile
import subprocess
import sys
import time
from urllib.parse import urlparse

import numpy as np

VK = 'https://vkvideo.ru/video'
YTDLP = [sys.executable, '-m', 'yt_dlp', '--ignore-config', '--no-playlist',
         '--no-progress', '--socket-timeout', '15', '--retries', '1']


def run(args, limit, read=False):
    return subprocess.run(args, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE if read else subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL, check=True, timeout=limit).stdout


def numeric_state(image):
    """White score glyphs only, excluding names and the changeable background."""
    if image.shape != (96, 184):
        raise ValueError('unexpected score strip')
    cells = np.stack([image[y-14:y+14,x-21:x+21]
                      for x in (41,96,151) for y in (24,64)])
    digits = cells > 165
    area = digits.sum((1,2))
    valid = ((area > 50) & (area < 470) & (np.median(cells,axis=(1,2)) < 125)
             & (digits[:,:2].sum((1,2))+digits[:,-2:].sum((1,2)) < 14))
    if not valid[:2].all():
        return None
    digits[~valid] = False
    return digits



class RemoteVideo(io.RawIOBase):
    """Read bounded chunks of a public direct video with standard HTTP Range requests."""

    def __init__(self, url):
        from urllib.request import Request, urlopen
        self._url = url
        self.position = 0
        self.requests = 0
        self.chunk = b''
        self.offset = 0
        self._open = lambda a,b: urlopen(Request(self._url, headers={
            'Range': 'bytes=%d-%d' % (a,b), 'Accept-Encoding': 'identity'}), timeout=15)
        with self._open(0, 31) as response:
            header = response.headers.get('Content-Range','')
            if response.status != 206 or not header.startswith('bytes 0-31/'):
                raise OSError('range unsupported')
            self.size = int(header.split('/')[-1])
            if not 32 <= self.size <= 2500000000:
                raise ValueError('unexpected source size')

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, n, whence=0):
        target = (0, self.position, self.size)[whence]+n
        if target < 0:
            raise OSError('negative position')
        self.position = target
        return target

    def read(self, n=-1):
        if self.position >= self.size:
            return b''
        if not self.offset <= self.position < self.offset+len(self.chunk):
            self.requests += 1
            if self.requests > 80:
                raise OSError('sparse read budget reached')
            a = self.position
            b = min(a+512*1024,self.size)-1
            with self._open(a,b) as response:
                expected = 'bytes %d-%d/%d' % (a,b,self.size)
                if response.status != 206 or response.headers.get('Content-Range') != expected:
                    raise OSError('incorrect range')
                self.chunk = response.read(b-a+1)
            self.offset = a
        index = self.position-self.offset
        value = self.chunk[index:] if n < 0 else self.chunk[index:index+n]
        self.position += len(value)
        return value


def sample(url, duration):
    import av
    seen = []
    frames = 0
    with RemoteVideo(url) as remote, av.open(remote, format='mov', options={'enable_drefs':'0'}) as video:
        stream = video.streams.video[0]
        stream.codec_context.thread_count = 1
        stream.codec_context.skip_frame = 'NONKEY'
        for part in (.13, .5, .85, .29, .65, .96, .39, .74, .20, .57, .9, .45):
            video.seek(int(duration*part/stream.time_base), stream=stream)
            frame = next(video.decode(stream), None)
            if frame is None:
                break
            raw = frame.reformat(width=1920,height=1080,format='gray').to_ndarray()
            frames += 1
            state = numeric_state(raw[40:136,360:544])
            if state is not None and all(np.count_nonzero(state != prev)>140 for prev in seen):
                seen.append(state)
            if len(seen) >= 5:
                break
    return frames, len(seen)


def silent_copy(src, dest):
    import av
    with av.open(str(src),format='mov',options={'protocol_whitelist':'file'}) as inp:
        with av.open(str(dest), 'w',format='mp4') as out:
            video = inp.streams.video[0]
            target = out.add_stream_from_template(video)
            for packet in inp.demux(video):
                if packet.dts is not None:
                    packet.stream = target
                    out.mux(packet)


def probe(vid):
    result = {'id':vid}
    try:
        info = json.loads(run(YTDLP+['--skip-download','--dump-single-json',VK+vid],45,True))
        duration = int(info.get('duration') or 0)
        result['duration'] = duration
        if not 750 <= duration <= 12000:
            return result
        by_id = {f['format_id']: f.get('url','') for f in info.get('formats',[])}
        for kind in ('url720','url1080','url480'):
            url = by_id.get(kind,'')
            if urlparse(url).scheme != 'https':
                continue
            try:
                frames, states = sample(url,duration)
            except (ValueError, IndexError, OSError, RuntimeError) as exc:
                result['sampleError'] = type(exc).__name__
                if hasattr(exc, 'code'):
                    result['status'] = exc.code
                    break
                continue
            result.update(samples=frames, states=states)
            if frames:
                break
        if not result.get('samples'):
            result['error'] = 'no sampled frames'
    except (ValueError, OSError, subprocess.SubprocessError):
        result['error'] = 'probe failed'
    return result


def main(catalog, out):
    if importlib.util.find_spec('av') is None:
        run([sys.executable,'-m','pip','install','--disable-pip-version-check',
             '--no-cache-dir','--only-binary=:all:','-q','av==19.1.0'],160)
    run([sys.executable,'-m','pip','install','--disable-pip-version-check',
         '--no-cache-dir','-q','yt-dlp==2026.12.12'],120)
    records = []
    start = time.monotonic()
    with ThreadPoolExecutor(2) as pool:
        for i in range(0,len(catalog),2):
            if time.monotonic()-start > 2100:
                break
            for item in pool.map(probe,catalog[i:i+2]):
                records.append(item)
                print('screen',item,flush=True)
                (out/'screening.json').write_text(json.dumps(records))
    chosen = [r for r in records if r.get('states',0)>=5]
    for item in sorted(chosen,key=lambda r:r['duration'])[:2]:
        vid = item['id']
        dest = out/(vid.split('_')[1]+'.mp4')
        try:
            with tempfile.TemporaryDirectory() as tmp:
                raw = Path(tmp)/'original.mp4'
                run(YTDLP+['--max-filesize','1800M','-f','url1080','-o',str(raw),VK+vid],1200)
                silent_copy(raw,dest)
            item['savedSilentVideo'] = True
        except (ValueError,KeyError,IndexError,RuntimeError,OSError,subprocess.SubprocessError):
            dest.unlink(missing_ok=True)
            item['error'] = 'download failed'
        (out/'screening.json').write_text(json.dumps(records))
    print('Screened',len(records),'candidates',len(chosen),flush=True)


if __name__ == '__main__':
    catalog = Path(__file__).parent/'kaggle/plai-ten-v2/catalog.json'
    main(json.loads(catalog.read_text())[14:],Path('/kaggle/working'))
