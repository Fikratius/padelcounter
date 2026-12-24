import base64,io,tarfile,subprocess,sys,os,json,hashlib
from pathlib import Path
root=Path('/kaggle/input'); out=Path('/kaggle/working'); repo=Path('/tmp/swoosh-twin-code'); repo.mkdir()
import shutil
code=next(root.rglob("plai_twin_pipeline.py")).parents[1]
shutil.copytree(code,repo,dirs_exist_ok=True)
(repo/'benchmark/__init__.py').touch()
subprocess.run([sys.executable,'-m','pip','install','av==16.1.0'],check=True,timeout=300)
video=next(root.rglob('*456242152*.mp4')); pose=next(root.rglob('pose.json')); weights=next(root.rglob('ball.pt')); calibration=next(root.rglob('calibration.json'))
assert hashlib.sha256(weights.read_bytes()).hexdigest()=='f5e5b970854b8c5780e685825ba17c31e234bf4cef81c0b110ad8d0f9db73516'
assert hashlib.sha256(video.read_bytes()).hexdigest()=='0b538471853d0deb6719af6bcadceb0dab3d3cfb4ff6c26aeb32114b69e6c401'
subprocess.run([sys.executable,'-m','swoosh500.plai_twin_pipeline',str(video),str(pose),str(repo/'benchmark/source_vision/plai_geometry_experimental.json'),str(weights),str(calibration),str(out/'pilot'),'--end','60','--near-team','0','--mount','1','--export-pseudo','--match-id','plai-456242152'],cwd=repo,check=True)
