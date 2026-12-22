"""Validate immutable raw prototype capture bundles before any inference."""
import argparse,hashlib,json,math
from pathlib import Path

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def validate(root):
    root=Path(root).resolve();m=json.loads((root/'capture.json').read_text())
    if m['schema']!='swoosh-physical-capture-v1' or m['source']!='physical':raise ValueError('physical capture required')
    if not isinstance(m['match_id'],str) or not m['match_id'].strip():raise ValueError('missing match ID')
    if m['clock_domain']!='shared_monotonic_ns':raise ValueError('shared clock required')
    if [c['id'] for c in m['cameras']]!=['C1','C2','C3','C4']:raise ValueError('four ordered cameras required')
    if len({c['serial'] for c in m['cameras']})!=4:raise ValueError('duplicate camera serial')
    seen=set();report={}
    for c in m['cameras']:
        for key in ('video','timestamps','calibration'):
            a=c[key];p=(root/a['path']).resolve()
            if not p.is_relative_to(root) or p in seen or not p.is_file() or digest(p)!=a['sha256']:raise ValueError('invalid artifact '+key)
            seen.add(p)
        rows=json.loads((root/c['timestamps']['path']).read_text());prev=-1
        for i,r in enumerate(rows):
            t=r['capture_ns'];arrival=r['arrival_ns']
            if r['frame']!=i or type(t)!=int or type(arrival)!=int or t<=prev or arrival<t:raise ValueError('invalid capture clock')
            prev=t
        if len(rows)<2:raise ValueError('insufficient frames')
        report[c['id']]={'frames':len(rows),'first_ns':rows[0]['capture_ns'],'last_ns':prev}
    overlap=min(r['last_ns'] for r in report.values())-max(r['first_ns'] for r in report.values())
    if overlap<=0:raise ValueError('no common capture interval')
    return {'match_id':m['match_id'],'manifest_sha256':digest(root/'capture.json'),'cameras':report,'overlap_ns':overlap,'integrityPassed':True,'syncCertified':False,'calibrationCertified':False,'trainingEligible':False,'scoreCertified':False}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();print(json.dumps(validate(a.root),indent=2))
