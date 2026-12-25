import modal
app=modal.App('swoosh-v3-threshold-sweep');vol=modal.Volume.from_name('swoosh-results')
@app.function(image=modal.Image.debian_slim().pip_install('numpy').pip_install('torch',index_url='https://download.pytorch.org/whl/cpu'),volumes={'/results':vol},timeout=180)
def run():
 import torch,numpy as np,json
 from pathlib import Path
 from torch import nn
 p=Path('/results/shadow-audit');net=nn.Sequential(nn.Conv2d(3,12,3,2,1),nn.BatchNorm2d(12),nn.ReLU(),nn.Conv2d(12,20,3,2,1),nn.BatchNorm2d(20),nn.ReLU(),nn.Conv2d(20,24,3,2,1),nn.BatchNorm2d(24),nn.ReLU(),nn.Flatten(),nn.Linear(96,1));net.load_state_dict(torch.load(p/'v3-shadow-ball.pt',map_location='cpu',weights_only=True)['model']);net.eval();torch.set_num_threads(2);out={}
 for match in ['456242234','456242455']:
  a=np.load(p/(match+'.npz'));y=a['y'];
  with torch.no_grad():q=net(torch.from_numpy(a['patches']).float()/127.5-1).flatten().sigmoid().numpy()
  rows=[]
  for lo,hi in zip([0,.1,.2,.3,.4,.5,.7,.9],[.1,.2,.3,.4,.5,.7,.9,1.00001]):
   m=(q>=lo)&(q<hi);rows.append(dict(lo=lo,hi=hi,n=int(m.sum()),positive=int(y[m].sum()),mean=float(q[m].mean()) if m.any() else None))
  h=np.load(p/(match+'-hard.npz'));
  with torch.no_grad():hq=net(torch.from_numpy(h['patches']).float()/127.5-1).flatten().sigmoid().numpy()
  pred=q>=.5;tp=int((pred&(y==1)).sum());fp=int((pred&(y==0)).sum());fn=int((~pred&(y==1)).sum());out[match]=dict(tp=tp,fp=fp,fn=fn,f1=2*tp/max(1,2*tp+fp+fn),hardCorrected=int(((hq>=.5)==h['y']).sum()),hardTotal=len(hq),brier=float(np.mean((q-y)**2)),independentGroundTruth=False)
  out[match]['thresholds']=[dict(threshold=t,tp=int(((q>=t)&(y==1)).sum()),fp=int(((q>=t)&(y==0)).sum()),fn=int(((q<t)&(y==1)).sum())) for t in [.1,.2,.3,.4,.5,.6,.7,.8,.9]]
 (p/'v3-threshold-sweep.json').write_text(json.dumps(out,indent=2));vol.commit();return out
@app.local_entrypoint()
def main():print(run.remote())
