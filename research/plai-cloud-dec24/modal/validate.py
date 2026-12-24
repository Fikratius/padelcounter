import modal
app=modal.App('swoosh-ten-camera-validation');vol=modal.Volume.from_name('swoosh-results')
@app.function(image=modal.Image.debian_slim().pip_install('numpy').pip_install('torch',index_url='https://download.pytorch.org/whl/cpu'),volumes={'/results':vol},timeout=180)
def run():
 import torch,numpy as np,json
 from pathlib import Path
 from torch import nn
 p=Path('/results/shadow-audit');a=np.load(p/'456242234.npz');s=torch.load(p/'ten-ball.pt',map_location='cpu',weights_only=True);net=nn.Sequential(nn.Conv2d(3,12,3,2,1),nn.BatchNorm2d(12),nn.ReLU(),nn.Conv2d(12,20,3,2,1),nn.BatchNorm2d(20),nn.ReLU(),nn.Conv2d(20,24,3,2,1),nn.BatchNorm2d(24),nn.ReLU(),nn.Flatten(),nn.Linear(96,1));net.load_state_dict(s['model']);net.eval();torch.set_num_threads(2)
 with torch.no_grad():prob=net(torch.from_numpy(a['patches']).float()/127.5-1).flatten().sigmoid().numpy()
 result={}
 for k in range(4):
  mask=a['index']%4==k;y=a['y'][mask];q=prob[mask];rows=[]
  for cut in (.5,.4,.3,.2,.1):
   tp=int(((q>=cut)&(y==1)).sum());fp=int(((q>=cut)&(y==0)).sum());fn=int(((q<cut)&(y==1)).sum());rows.append(dict(threshold=cut,tp=tp,fp=fp,fn=fn,recall=tp/max(1,tp+fn),precision=tp/max(1,tp+fp)))
  result[f'C{k+1}']=dict(positives=int(y.sum()),negatives=int(len(y)-y.sum()),metrics=rows)
 (p/'ten-camera-validation.json').write_text(json.dumps(result,indent=2));vol.commit();return result
@app.local_entrypoint()
def main():print(run.remote())
