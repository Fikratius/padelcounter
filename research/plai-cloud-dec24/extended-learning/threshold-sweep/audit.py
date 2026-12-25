import modal
app=modal.App('swoosh-v2-threshold-sweep');vol=modal.Volume.from_name('swoosh-results')
@app.function(image=modal.Image.debian_slim().pip_install('numpy').pip_install('torch',index_url='https://download.pytorch.org/whl/cpu'),volumes={'/results':vol},timeout=180)
def run():
 import torch,numpy as np,json
 from pathlib import Path
 from torch import nn
 p=Path('/results/shadow-audit');net=nn.Sequential(nn.Conv2d(3,12,3,2,1),nn.BatchNorm2d(12),nn.ReLU(),nn.Conv2d(12,20,3,2,1),nn.BatchNorm2d(20),nn.ReLU(),nn.Conv2d(20,24,3,2,1),nn.BatchNorm2d(24),nn.ReLU(),nn.Flatten(),nn.Linear(96,1));net.load_state_dict(torch.load(p/'v2-shadow-ball.pt',map_location='cpu',weights_only=True)['model']);net.eval();torch.set_num_threads(2);out={}
 for match in ['456242234','456242455']:
  a=np.load(p/(match+'.npz'));y=a['y'];
  with torch.no_grad():q=net(torch.from_numpy(a['patches']).float()/127.5-1).flatten().sigmoid().numpy()
  rows=[]
  for lo,hi in zip([0,.1,.2,.3,.4,.5,.7,.9],[.1,.2,.3,.4,.5,.7,.9,1.00001]):
   m=(q>=lo)&(q<hi);rows.append(dict(lo=lo,hi=hi,n=int(m.sum()),positive=int(y[m].sum()),mean=float(q[m].mean()) if m.any() else None))
  cams=[]
  for threshold in [.2,.3,.4,.5,.6,.7,.8]:
   for c in range(4):
    m=a['index']%4==c;v=y[m];z=q[m]>=threshold;tp=int((z&(v==1)).sum());fp=int((z&(v==0)).sum());fn=int((~z&(v==1)).sum());cams.append(dict(threshold=threshold,camera=c+1,n=int(m.sum()),tp=tp,fp=fp,fn=fn))
  out[match]=dict(cameras=cams,independentGroundTruth=False)
 (p/'v2-threshold-sweep.json').write_text(json.dumps(out,indent=2));vol.commit();return out
@app.local_entrypoint()
def main():print(run.remote())
