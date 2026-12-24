import modal
app=modal.App('swoosh-shadow-miss-audit');vol=modal.Volume.from_name('swoosh-results')
@app.function(image=modal.Image.debian_slim().pip_install('numpy','pillow').pip_install('torch',index_url='https://download.pytorch.org/whl/cpu'),volumes={'/results':vol},timeout=300)
def run():
 import torch,numpy as np,json,hashlib
 from pathlib import Path
 from torch import nn
 from PIL import Image,ImageDraw
 p=Path('/results/shadow-audit');m=json.loads((p/'manifest.json').read_text());assert hashlib.sha256((p/'candidates.npz').read_bytes()).hexdigest()==m['sha256'];a=np.load(p/'candidates.npz');s=torch.load(p/'shadow-ball.pt',map_location='cpu',weights_only=True)
 net=nn.Sequential(nn.Conv2d(3,12,3,2,1),nn.BatchNorm2d(12),nn.ReLU(),nn.Conv2d(12,20,3,2,1),nn.BatchNorm2d(20),nn.ReLU(),nn.Conv2d(20,24,3,2,1),nn.BatchNorm2d(24),nn.ReLU(),nn.Flatten(),nn.Linear(96,1));net.load_state_dict(s['model']);net.eval();torch.set_num_threads(2)
 with torch.no_grad():prob=net(torch.from_numpy(a['patches']).float()/127.5-1).flatten().sigmoid().numpy()
 ids=np.flatnonzero((a['y']==1)&(prob<s['threshold']));rows=[];im=Image.new('RGB',(320,max(1,len(ids))*80),'white');d=ImageDraw.Draw(im)
 for j,i in enumerate(ids):
  for k in range(3):im.paste(Image.fromarray(a['patches'][i,k]).resize((64,64)),(k*64,j*80))
  idx=int(a['index'][i]);rows.append(dict(index=int(i),frame=idx//4,camera=idx%4+1,prob=float(prob[i])));d.text((195,j*80),f'C{idx%4+1} F{idx//4} {prob[i]:.3f}',fill='black')
 im.save(p/'misses.jpg');(p/'misses.json').write_text(json.dumps(rows,indent=2));vol.commit();return dict(misses=len(rows),path=str(p),threshold=s['threshold'])
@app.local_entrypoint()
def main():print(run.remote())
