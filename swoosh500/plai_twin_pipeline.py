"""Experimental raw PLAI to original four-camera Twin, with separate reference check."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from .twin_match_worker import run


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('video','pose','geometry','weights','calibration','out'): p.add_argument(name,type=Path)
    p.add_argument('--end',type=float,required=True)
    p.add_argument('--near-team',type=int,choices=(0,1),required=True)
    p.add_argument('--mount',type=int,choices=(-1,1),required=True)
    p.add_argument('--appearance-weights',type=Path)
    p.add_argument('--pose-weights',type=Path)
    p.add_argument('--recover-serves',action='store_true')
    p.add_argument('--export-pseudo',action='store_true')
    p.add_argument('--match-id')
    p.add_argument('--reference',type=Path)
    p.add_argument('--reference-sha')
    a=p.parse_args()
    if bool(a.reference) != bool(a.reference_sha): p.error('reference and independently registered SHA required together')
    if a.export_pseudo and not a.match_id: p.error('match ID required for pseudo labels')
    if a.end <= 0: p.error('positive duration required')
    a.out.mkdir(parents=True,exist_ok=False)
    recon=a.out/'reconstruction'
    subprocess.run([sys.executable,'benchmark/source_vision/run_plai_pipeline.py',str(a.video),str(a.pose),str(recon),'--end',str(a.end),'--geometry',str(a.geometry),'--near-team',str(a.near_team),'--reconstruct-only']+(['--recover-serves'] if a.recover_serves else [])+(['--pose-weights',str(a.pose_weights.resolve())] if a.pose_weights else [])+(['--appearance-weights',str(a.appearance_weights.resolve())] if a.appearance_weights else []),check=True)
    twin=a.out/'twin'
    run(recon/'scene.json',recon/'people.json',a.weights,a.calibration,twin,0,a.near_team,a.mount)
    manifest=json.loads((twin/'prediction-manifest.json').read_text())
    if a.reference:
        for name,digest in manifest['predictions'].items():
            pred=twin/name
            if hashlib.sha256(pred.read_bytes()).hexdigest()!=digest: raise RuntimeError('prediction changed')
            subprocess.run([sys.executable,'benchmark/source_vision/check_external_score.py',str(pred),str(a.reference),str(twin/name.replace('.pred.','.check.')),'--prediction-sha',digest,'--reference-sha',a.reference_sha],check=True)
            if hashlib.sha256(pred.read_bytes()).hexdigest()!=digest: raise RuntimeError('prediction changed during check')
    if a.export_pseudo:
        subprocess.run([sys.executable,'-m','swoosh500.twin_pseudo_labels',str(twin/'pixels'),str(twin/'rendered/truth.json'),str(a.out/'pseudo'),'--match-id',a.match_id],check=True)
    (a.out/'pipeline.json').write_text(json.dumps(dict(physicalCapture=False,trainingPerformed=False,scoreCertified=False,referenceProvided=bool(a.reference),predictions=manifest['predictions']),indent=2))

if __name__=='__main__': main()
