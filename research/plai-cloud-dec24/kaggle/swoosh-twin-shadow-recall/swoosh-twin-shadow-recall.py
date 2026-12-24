import torch,numpy as np,json,hashlib,copy
from pathlib import Path
from torch import nn
root=Path('/kaggle/input');out=Path('/kaggle/working');torch.manual_seed(502);torch.set_num_threads(2)
class BallNet(nn.Sequential):
 def __init__(self):super().__init__(nn.Conv2d(3,12,3,2,1),nn.BatchNorm2d(12),nn.ReLU(),nn.Conv2d(12,20,3,2,1),nn.BatchNorm2d(20),nn.ReLU(),nn.Conv2d(20,24,3,2,1),nn.BatchNorm2d(24),nn.ReLU(),nn.Flatten(),nn.Linear(96,1))
 def forward(self,x):return super().forward(x.float()/127.5-1.).flatten()
base=next(p for p in root.rglob('ball.pt') if hashlib.sha256(p.read_bytes()).hexdigest()=='f5e5b970854b8c5780e685825ba17c31e234bf4cef81c0b110ad8d0f9db73516');state=torch.load(base,map_location='cpu',weights_only=True);net=BallNet();net.load_state_dict(state['model']);data={}
for p in root.rglob('candidates.npz'):
 m=json.loads(p.with_name('manifest.json').read_text());assert hashlib.sha256(p.read_bytes()).hexdigest()==m['sha256'];a=np.load(p,allow_pickle=False);data[m['match_id']]=(torch.from_numpy(a['patches']),torch.from_numpy(a['y']).float())
assert len(data)==4
hold='plai-456242190';train=[v for k,v in data.items() if k not in (hold,'plai-456242164')];x=torch.cat([v[0] for v in train]);y=torch.cat([v[1] for v in train]);cut=float(state['threshold'])
def evaluate(model):
 model.eval();a,b=data[hold]
 with torch.no_grad():pred=torch.cat([model(t).sigmoid() for t in a.split(256)])>=cut
 tp=int((pred & (b==1)).sum());fp=int((pred & (b==0)).sum());fn=int((~pred & (b==1)).sum());return dict(tp=tp,fp=fp,fn=fn,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),f1=2*tp/max(1,2*tp+fp+fn))
before=evaluate(net);opt=torch.optim.AdamW(net.parameters(),lr=0.0001);net.train();losses=[]
for idx in torch.randperm(len(y)).split(128):
 opt.zero_grad();loss=nn.functional.binary_cross_entropy_with_logits(net(x[idx]),y[idx],pos_weight=torch.tensor(2.0));loss.backward();opt.step();losses.append(float(loss.detach()))
net.eval(); a,b=data["plai-456242164"];
with torch.no_grad(): probs=torch.cat([net(z).sigmoid() for z in a.split(256)])
choices=[]
for c in np.linspace(.05,.95,91):
 pred=probs>=c; tp=int((pred & (b==1)).sum()); fp=int((pred & (b==0)).sum()); fn=int((~pred & (b==1)).sum()); precision=tp/max(1,tp+fp); recall=tp/max(1,tp+fn)
 if precision>=.98: choices.append((recall,precision,float(c)))
if choices: cut=max(choices)[2]
after=evaluate(net);torch.save(dict(schema=state['schema'],model=net.state_dict(),threshold=cut,scoreEligible=False,experimental=True),out/'shadow-ball.pt');(out/'comparison.json').write_text(json.dumps(dict(before=before,after=after,train_matches=[k for k in data if k not in (hold,"plai-456242164")],validation="plai-456242164",selected_threshold=cut,holdout=hold,train_examples=len(y),loss=losses,independentGroundTruth=False,productionEligible=False,trainingPerformed=True),indent=2))
