"""Bounded experimental PLAI stage, isolated from reference scores."""
import json, os, signal, subprocess, sys, time
from pathlib import Path

def evaluate(job,lost,root):
    root=Path(root).resolve()
    def local(key):
        p=(root/job[key]).resolve()
        if not p.is_relative_to(root): raise ValueError('outside worker root')
        return p
    inputs=[local(k) for k in ('video','pose','geometry','weights','calibration')]
    if not all(p.is_file() for p in inputs): raise ValueError('missing input')
    out=local('output');duration=float(job['duration'])
    if not 0<duration<=120 or out.exists(): raise ValueError('invalid pilot bounds')
    near=int(job['near_team']);mount=int(job['mount'])
    if near not in (0,1) or mount not in (-1,1): raise ValueError('invalid geometry')
    if lost.is_set(): raise RuntimeError('lease lost')
    cmd=[sys.executable,'-m','swoosh500.plai_twin_pipeline',*map(str,inputs),str(out),'--end',str(duration),'--near-team',str(near),'--mount',str(mount)]
    if job.get('pose_weights'): cmd+=['--pose-weights',str(local('pose_weights'))]
    with subprocess.Popen(cmd,cwd=Path(__file__).resolve().parents[1],start_new_session=True) as proc:
        deadline=time.monotonic()+1800
        while proc.poll() is None:
            if lost.wait(1) or time.monotonic()>deadline:
                os.killpg(proc.pid,signal.SIGKILL);proc.wait();raise RuntimeError('lease lost or timeout')
        if proc.returncode: raise RuntimeError('PLAI failed')
    result=json.loads((out/'pipeline.json').read_text())
    if result.get('referenceProvided') is not False or result.get('scoreCertified') is not False: raise ValueError('invalid pilot manifest')
    return result
