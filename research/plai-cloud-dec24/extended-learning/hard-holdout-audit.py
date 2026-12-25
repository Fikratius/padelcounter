import modal
app=modal.App('swoosh-hard-holdout-audit');vol=modal.Volume.from_name('swoosh-results')
@app.function(image=modal.Image.debian_slim().pip_install('numpy').pip_install('torch',index_url='https://download.pytorch.org/whl/cpu'),volumes={'/results':vol},timeout=180)
def run():
 import torch,numpy as np,json
 from pathlib import Path
 from torch import nn
 p=Path('/results/shadow-audit');net=nn.Sequential(nn.Conv2d(3,12,3,2,1),nn.BatchNorm2d(12),nn.ReLU(),nn.Conv2d(12,20,3,2,1),nn.BatchNorm2d(20),nn.ReLU(),nn.Conv2d(20,24,3,2,1),nn.BatchNorm2d(24),nn.ReLU(),nn.Flatten(),nn.Linear(96,1));net.load_state_dict(torch.load(p/'ten-ball.pt',map_location='cpu',weights_only=True)['model']);net.eval();torch.set_num_threads(2);out={}
 for match in ['456242234','456242455']:
  a=np.load(p/(match+'.npz'));y=a['y'];
  with torch.no_grad():q=net(torch.from_numpy(a['patches']).float()/127.5-1).flatten().sigmoid().numpy()
  rows=[]
  for lo,hi in zip([0,.1,.2,.3,.4,.5,.7,.9],[.1,.2,.3,.4,.5,.7,.9,1.00001]):
   m=(q>=lo)&(q<hi);rows.append(dict(lo=lo,hi=hi,n=int(m.sum()),positive=int(y[m].sum()),mean=float(q[m].mean()) if m.any() else None))
  hard=((y==1)&(q<.5))|((y==0)&(q>=.5));np.savez_compressed(p/(match+'-hard.npz'),patches=a['patches'][hard],y=y[hard],index=a['index'][hard],baselineProbability=q[hard]);out[match]=dict(n=int(hard.sum()),falseNegative=int(((y==1)&hard).sum()),falsePositive=int(((y==0)&hard).sum()),independentGroundTruth=False,trainingEligible=False)
 (p/'hard-holdout.json').write_text(json.dumps(out,indent=2));vol.commit();return out
@app.local_entrypoint()
def main():print(run.remote())
