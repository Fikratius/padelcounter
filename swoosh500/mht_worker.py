"""Bounded offline MHT diagnostic; no reference score input."""
import json, subprocess, time
from pathlib import Path

def evaluate(job,lost,root):
    root=Path(root).resolve()
    def local(key):
        p=(root/job[key]).resolve()
        if not p.is_relative_to(root): raise ValueError('outside worker root')
        return p
    pixels,source,cal=map(local,('pixels','candidates','calibration'))
    out=local('output')
    if out.exists(): raise ValueError('output already exists')
    if lost.is_set(): raise RuntimeError('lease lost')
    script=Path(__file__).resolve().parents[1]/'benchmark/twin/topk-audit.js'
    with subprocess.Popen(['node',str(script),str(pixels),str(source),str(cal),str(out)]) as proc:
        deadline=time.monotonic()+900
        while proc.poll() is None:
            if lost.wait(1) or time.monotonic()>deadline:
                proc.kill();proc.wait();raise RuntimeError('lease lost or timeout')
        if proc.returncode: raise RuntimeError('MHT failed')
    result=json.loads(out.read_text())
    if result.get('scoreEligible') is not False: raise ValueError('invalid audit')
    for variant in [result['top1'],result['top3'],*result['seedSweep']]: variant.pop('selections',None)
    return result
