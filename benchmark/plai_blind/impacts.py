"""Optional high-frequency impact timing control. Never infer teams or decode words."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.signal import find_peaks

from benchmark.plai_input.intake import private_path
from .replay import LOCAL, probe, save, sha

HZ = 200


def attacks(path):
    """Adapt court_video.transients. Discard audio as each 5-ms envelope is extracted."""
    cmd = ['ffmpeg','-nostdin','-v','error','-xerror',*LOCAL,'-i',str(path),
           '-map','0:a:0','-vn','-sn','-dn','-af',
           'aresample=16000:async=1:first_pts=0,highpass=f=1600,lowpass=f=7000',
           '-ar','16000','-ac','1','-f','s16le','pipe:1']
    pieces = []
    with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL) as proc:
        try:
            while raw := proc.stdout.read(32000):
                pcm = np.frombuffer(raw,dtype='<i2',count=(len(raw)//160)*80).astype(float)
                if len(pcm):
                    pieces.append(abs(np.diff(pcm.reshape(-1,80),axis=1)).mean(axis=1))
            if proc.wait() or not pieces:
                raise ValueError('no usable synchronized audio')
        finally:
            if proc.poll() is None:
                proc.kill()
    return np.concatenate(pieces)


def impulses(env):
    """Isolated attacks above a local noise floor, bins measured in 5 ms."""
    # Two-second neighbourhoods, overlapping by one second, never estimate from the score.
    centers = np.arange(0,len(env),HZ)
    floor = np.array([np.median(env[max(0,i-HZ):i+HZ]) for i in centers])
    ratio = env / np.maximum(24,np.interp(np.arange(len(env)),centers,floor))
    peaks,_ = find_peaks(ratio,distance=35,height=5,prominence=3)
    result = []
    for i in peaks:
        if i<12 or i+16>=len(env):
            continue
        before, after = np.median(env[i-12:i-2]), np.median(env[i+6:i+16])
        if env[i] >= 4*max(24,before) and env[i] >= 2*max(24,after):
            result.append(i/HZ)
    return result


def groups(peaks,duration):
    """Merge short echoes and seek sustained exchanges followed by a quiet interval."""
    events, chain = [], []
    for t in [*peaks,duration]:
        if chain and t-chain[-1] >= 2.5:
            if len(chain)>=4 and 2<=chain[-1]-chain[0]<=90:
                events.append(dict(start=chain[0],t=chain[-1],team=None,impulses=len(chain)))
            chain = []
        if not chain or t-chain[-1]>=.35:
            chain.append(t)
    return events


def analyze(video, expected, out):
    video, out = private_path(video), private_path(out)
    if video.suffix.lower()!='.mp4' or sha(video)!=expected or out.exists():
        raise ValueError('wrong source or existing output')
    duration,_ = probe(video)
    audio = subprocess.check_output(['ffprobe','-v','error',*LOCAL,'-select_streams','a:0',
                                     '-show_entries','stream=start_time,duration','-of','json',str(video)])
    streams = json.loads(audio)['streams']
    if not streams:
        return dict(status='no_audio', scoreCertified=False)
    if abs(float(streams[0]['start_time']))>.25 or abs(float(streams[0]['duration'])-duration)>.5:
        return dict(status='unsynchronized', scoreCertified=False)
    env = attacks(video)
    if abs(len(env)/HZ-duration)>.5 or sha(video)!=expected:
        raise ValueError('recording or clock changed')
    hits = impulses(env)
    rows = groups(hits,duration)
    # Video pixels never enter the detector. No score or winner labels enter this file.
    doc = dict(schema='plai-blind-prediction-v1',method='audio-impulses-only-v1',
               videoSha256=expected, duration=duration, rules=dict(format='golden',setsToWin=2),
               points=rows, visualInput=False, overlayMasked=True, referenceProvided=False,
               manual=False, complete=False, heldOut=False, scoreCertified=False,
               scoreEligible=False, teamMappingVerified=False, estimated=True)
    return dict(status='timing_only',impulses=len(hits),windows=len(rows),predictionSha256=save(doc,out),
                scoreCertified=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video',type=Path)
    parser.add_argument('--expect-sha256',required=True)
    parser.add_argument('--out',type=Path,required=True)
    a = parser.parse_args()
    print(json.dumps(analyze(a.video,a.expect_sha256,a.out)))


if __name__=='__main__':
    main()
