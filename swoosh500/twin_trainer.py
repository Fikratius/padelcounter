"""Original Twin training adapter for the existing leased cloud worker."""
import hashlib,json,tempfile
from pathlib import Path
from .learning_registry import manifest_id

def train(job,resume,lost):
    import torch
    from benchmark.twin.train import train as fit
    corpus,crops=Path(job['corpus_path']),Path(job['crops_path'])
    digest=hashlib.sha256()
    for root in (corpus,crops):
        for p in sorted(root.rglob('*')):
            if p.is_file():
                digest.update(str(p.relative_to(root)).encode()+b'\0')
                digest.update(hashlib.sha256(p.read_bytes()).digest())
    pseudo=Path(job['pseudo_path']) if job.get('pseudo_path') else None
    if pseudo:
        for name in ('manifest.json','candidates.npz'):digest.update(hashlib.sha256((pseudo/name).read_bytes()).digest())
    if digest.hexdigest()!=job['dataset_sha256']:raise ValueError('dataset checksum mismatch')
    epochs=int(job.get('epochs',1))
    if not 1<=epochs<=8:raise ValueError('invalid epoch budget')
    out=Path(tempfile.mkdtemp(prefix='swoosh-twin-'))
    def guard():
        if lost.is_set():raise RuntimeError('lease lost')
    previous=None
    if resume:
        cursor=json.loads((resume/'cursor.json').read_text())
        if cursor['dataset_sha256']!=job['dataset_sha256']:raise ValueError('dataset changed')
        previous=resume/'continuation.pt'
    else:
        base=Path(job['baseline_path'])
        if hashlib.sha256(base.read_bytes()).hexdigest()!=job['baseline_sha256']:raise ValueError('baseline checksum mismatch')
    fit(corpus,crops,out,epochs=epochs,resume=None if resume else base,continuation=previous,guard=guard,pseudo=pseudo)
    guard()
    state=torch.load(out/'continuation.pt',map_location='cpu',weights_only=True)
    for key in ('optimizer','scheduler','rng'):torch.save(state[key],out/(key+'.pt'))
    (out/'cursor.json').write_text(json.dumps(dict(dataset_sha256=job['dataset_sha256'],epoch=state['epoch'],step=state['step'])))
    roles={'weights':'ball.pt','optimizer':'optimizer.pt','scheduler':'scheduler.pt','rng':'rng.pt','data_cursor':'cursor.json','continuation':'continuation.pt'}
    artifacts=[dict(role=r,name=f,bytes=(out/f).stat().st_size,sha256=hashlib.sha256((out/f).read_bytes()).hexdigest()) for r,f in roles.items()]
    return dict(kind='checkpoint',schema_version=1,code_commit=job['code_commit'],config_sha256=job['config_sha256'],environment_sha256=job['environment_sha256'],dataset_id=job['dataset_id'],global_step=state['step'],parents=[manifest_id(job['checkpoint'])] if resume else [],artifacts=artifacts),out
