"""One-command experimental PLAI replay; no reference score enters inference."""
import argparse,json,os,subprocess,sys
from pathlib import Path
if __package__:
 from .plai_visual import metadata, require_visual
else:
 from plai_visual import metadata, require_visual
BENCH=Path(__file__).resolve().parent
REPO=BENCH.parents[1]
def main():
 p=argparse.ArgumentParser();p.add_argument('video',type=Path);p.add_argument('pose',type=Path);p.add_argument('out',type=Path);p.add_argument('--end',type=float,required=True);p.add_argument('--geometry',type=Path);p.add_argument('--near-team',type=int,choices=[0,1],required=True);p.add_argument("--reconstruct-only",action="store_true");p.add_argument("--recover-serves",action="store_true");p.add_argument("--pose-weights",type=Path);p.add_argument("--appearance-weights",type=Path)
 p.add_argument('--segment-start',type=int,default=0,help='absolute seconds, reconstruction only')
 a=p.parse_args()
 if a.segment_start < 0 or a.segment_start >= a.end or (a.segment_start and not a.reconstruct_only):
  p.error('invalid reconstruction interval')
 if a.out.exists() and (a.segment_start or any(a.out.iterdir())):
  p.error('PLAI requires fresh output, cached features may be unmasked or audio-assisted')
 if a.appearance_weights and not a.appearance_weights.is_file():p.error("appearance checkpoint missing")
 if a.pose_weights and not a.pose_weights.is_file():p.error("pose checkpoint missing")
 a.out.mkdir(parents=True,exist_ok=True)
 cal=json.loads(a.pose.read_text()); cal['C']=[10-cal['C'][0],20-cal['C'][1],cal['C'][2]]
 cal['R']=[[-x,-y,z] for x,y,z in cal['R']];cal['f']*=.5;cal['c']=[x*.5 for x in cal['c']];cal.setdefault('k2',0)
 # People module uses the opposite longitudinal convention from scene output.
 camera=a.out/'people-camera.json';camera.write_text(json.dumps(cal))
 env=dict(os.environ,SWOOSH_EXPERIMENTAL_CAMERA=str(a.pose.resolve()))
 stages=[]
 def run(name,cmd,outputs):
  if any(x.exists() for x in outputs): raise ValueError('refusing unverified cached PLAI stage')
  r=subprocess.run([str(x) for x in cmd],env=env,check=False)
  stages.append({'stage':name,'exit':r.returncode})
  (a.out/'progress.json').write_text(json.dumps(stages,indent=2))
  if r.returncode or not all(x.exists() for x in outputs): raise RuntimeError(name)
 positions=[];people=[]
 for i,start in enumerate(range(a.segment_start,int(a.end)+1,60)):
  end=min(start+60,a.end)
  # Fold a fractional tail into the preceding chunk instead of dropping it.
  if 0<a.end-end<.5:end=a.end
  if end-start<.5:break
  d=a.out/f'chunk-{i:04d}';d.mkdir(exist_ok=True)
  pixels=d/'pixels.json';scene=d/'scene.json';persons=d/'people.json'
  run(f'pixels-{i}',[sys.executable,BENCH/'court_video.py',a.video,max(0,start-.2),end,pixels,'--visual-only','--plai']+(['--geometry',a.geometry] if a.geometry else [])+(['--appearance-weights',a.appearance_weights] if a.appearance_weights else []),[pixels])
  require_visual(json.loads(pixels.read_bytes()))
  run(f'scene-{i}',['node',BENCH/'rig_pari_scene.js',pixels,scene],[scene])
  run(f'people-{i}',[sys.executable,BENCH/'rig_pari_people.py',a.video,start,a.pose_weights or 'unused',camera,persons,'--plai','--end',end,'--silhouettes' if a.pose_weights else '--foreground-only'],[persons])
  if a.recover_serves:
   recovered=d/'recovered.json';diagnostics=d/'recovery.json'
   run(f'recover-{i}',[sys.executable,'-m','benchmark.twin.recover_serves',pixels,scene,persons,recovered,diagnostics,"--returns"],[recovered,diagnostics])
   scene=recovered
  positions.extend(q for q in json.loads(scene.read_text())['positions'] if q[0]>=start)
  people.extend(json.loads(persons.read_text()))
 if not stages: raise ValueError('empty PLAI interval')
 scene=a.out/'scene.json';scene.write_text(json.dumps({'source':'PLAI','start':a.segment_start,'end':a.end,'positions':positions}))
 persons=a.out/'people.json';persons.write_text(json.dumps(people))
 if a.reconstruct_only:
  (a.out/'report.json').write_text(json.dumps({**metadata(),'stages':stages,'physicalCapture':False,'scoreCertified':False,'trainingPerformed':False,'reconstructionOnly':True,'appearanceEnabled':bool(a.appearance_weights),'peopleMode':'pose-two-scale-silhouettes' if a.pose_weights else 'foreground-only'},indent=2))
  return
 prefix=a.out/'rig';rays=a.out/'rig.rays.json';pred=a.out/'prediction.json'
 run('virtual-rig',['node',BENCH/'rig_pari_replay.js',scene,persons,prefix,1,2.5],[rays])
 run('estimated-score',['node',REPO/'engine/integration/rig-game.js',rays,a.near_team,pred,'--defer-low'],[pred])
 (a.out/'report.json').write_text(json.dumps({**metadata(),'stages':stages,'physicalCapture':False,'scoreCertified':False,'trainingPerformed':False,'limitations':['PARI pixel thresholds retained','pose plus silhouettes' if a.pose_weights else 'foreground player estimates only','assumed initial score and team mapping','no independent reference']},indent=2))
if __name__=='__main__':main()
