"""Resumable training adapter for the existing ball appearance Encoder."""
import hashlib
import json
import tempfile
from pathlib import Path

def train(job, resume, lost):
    import numpy as np
    import torch
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"benchmark/source_vision"))
    from ball_appearance_train import Encoder
    from .learning_registry import manifest_id
    dataset=Path(job["dataset_path"])
    with np.load(dataset,allow_pickle=False) as d:
        x=d["x"]; y=d["y"]
    if x.ndim!=4 or len(x)!=len(y) or not np.isin(y,[0,1]).all():
        raise ValueError("invalid labeled training tensor")
    if hashlib.sha256(dataset.read_bytes()).hexdigest()!=job["dataset_sha256"]:
        raise ValueError("dataset checksum mismatch")
    p=np.flatnonzero(y==1); n=np.flatnonzero(y==0)
    if len(p)<8 or len(n)<32: raise ValueError("insufficient supervision")
    steps=int(job["steps"])
    if not 1<=steps<=10000: raise ValueError("invalid step budget")
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    rng=np.random.default_rng(42)
    model=Encoder(x.shape[1]).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.StepLR(opt,1000,.9)
    step=0
    if resume:
        model.load_state_dict(torch.load(resume/"weights.pt",map_location=device,weights_only=True))
        opt.load_state_dict(torch.load(resume/"optimizer.pt",map_location=device,weights_only=True))
        scheduler.load_state_dict(torch.load(resume/"scheduler.pt",weights_only=True))
        state=torch.load(resume/"rng.pt",map_location="cpu",weights_only=True)
        torch.set_rng_state(state["torch"])
        if device=="cuda" and state.get("cuda"): torch.cuda.set_rng_state_all(state["cuda"])
        cursor=json.loads((resume/"cursor.json").read_text())
        if cursor["dataset_sha256"]!=job["dataset_sha256"]: raise ValueError("dataset changed")
        rng.bit_generator.state=cursor["numpy"]
        step=cursor["step"]
    model.train()
    for _ in range(steps):
        if lost.is_set(): raise RuntimeError("lease lost")
        i=np.r_[rng.choice(p,24),rng.choice(n,24)]
        a=torch.as_tensor(x[i],dtype=torch.float32,device=device)
        b=torch.as_tensor(y[i],dtype=torch.float32,device=device)
        logits,z=model(a)
        loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,b)
        opt.zero_grad(); loss.backward(); opt.step(); scheduler.step(); step+=1
    out=Path(tempfile.mkdtemp(prefix="swoosh-train-"))
    torch.save(model.state_dict(),out/"weights.pt")
    torch.save(opt.state_dict(),out/"optimizer.pt")
    torch.save(scheduler.state_dict(),out/"scheduler.pt")
    torch.save(dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all() if device=="cuda" else []),out/"rng.pt")
    (out/"cursor.json").write_text(json.dumps(dict(step=step,numpy=rng.bit_generator.state,dataset_sha256=job["dataset_sha256"])))
    roles=dict(weights="weights.pt",optimizer="optimizer.pt",scheduler="scheduler.pt",rng="rng.pt",data_cursor="cursor.json")
    artifacts=[dict(role=r,name=f,bytes=(out/f).stat().st_size,sha256=hashlib.sha256((out/f).read_bytes()).hexdigest()) for r,f in roles.items()]
    record=dict(kind="checkpoint",schema_version=1,code_commit=job["code_commit"],config_sha256=job["config_sha256"],environment_sha256=job["environment_sha256"],dataset_id=job["dataset_id"],global_step=step,parents=[manifest_id(job["checkpoint"])] if resume else [],artifacts=artifacts)
    return record,out
