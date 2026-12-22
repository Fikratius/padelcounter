"""Bounded Modal training compatibility smoke test; synthetic data only."""
import modal
app=modal.App("swoosh-learning-smoke")
image=modal.Image.debian_slim(python_version="3.12").pip_install("torch==2.5.1",index_url="https://download.pytorch.org/whl/cpu")
@app.function(image=image,cpu=1,memory=2048,timeout=120,max_containers=1)
def smoke():
    import torch, io, hashlib, json
    from torch import nn
    from torch.nn import functional as F
    class Encoder(nn.Module):
        def __init__(self,channels):
            super().__init__()
            self.body=nn.Sequential(nn.Conv2d(channels,16,3,padding=1),nn.GroupNorm(4,16),nn.SiLU(),nn.Conv2d(16,24,3,stride=2,padding=1),nn.GroupNorm(4,24),nn.SiLU(),nn.Conv2d(24,32,3,stride=2,padding=1),nn.GroupNorm(4,32),nn.SiLU(),nn.AdaptiveAvgPool2d((3,3)),nn.Flatten(),nn.Linear(288,32))
            self.head=nn.Linear(32,1)
        def forward(self,x):
            z=self.body(x);return self.head(z).squeeze(1),F.normalize(z,dim=1)
    
    torch.set_num_threads(1)
    torch.manual_seed(42)
    model=Encoder(9)
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    scheduler=torch.optim.lr_scheduler.StepLR(opt,step_size=1,gamma=.99)
    x=torch.rand(16,9,24,24)
    y=torch.arange(16)%2
    for _ in range(2):
        opt.zero_grad()
        loss=F.binary_cross_entropy_with_logits(model(x)[0],y.float())
        loss.backward()
        opt.step()
        scheduler.step()
    b=io.BytesIO()
    torch.save(dict(weights=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),rng=torch.get_rng_state(),data_cursor=2),b)
    b.seek(0)
    state=torch.load(b,weights_only=True)
    restored=Encoder(9)
    restored.load_state_dict(state["weights"])
    assert torch.equal(model(x)[0],restored(x)[0])
    return json.dumps(dict(synthetic=True,steps=2,checkpoint_sha256=hashlib.sha256(b.getvalue()).hexdigest(),checkpoint_bytes=len(b.getvalue()),weights_roundtrip=True,torch=str(torch.__version__)))
@app.local_entrypoint()
def main():
    import json
    print(smoke.remote())
