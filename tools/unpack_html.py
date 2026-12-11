"""Maintainer utility: split an existing stand release into separate source files."""
import argparse,hashlib,json,re
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('bundle',type=Path)
p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
a=p.parse_args()
raw=a.bundle.read_bytes().decode('utf-8')
r=a.root
pattern=re.compile(r'(<script\b[^>]*>)([\s\S]*?)(</script\s*>)',re.I)
files=[]
labels={16:'score-audit',17:'handoff-diagnostics',19:'one-camera-net',20:'cross-camera-bridge',21:'net-without-drop',22:'failed-return'}
current=None
def rep(m):
 global current
 opening,body,closing=m.groups();i=len(files)+1
 tag=re.search(r'\bid="([^"]+)"',opening)
 is_data='application/json' in opening.lower()
 if tag:
  current=tag[1]
  name=re.sub(r'[^a-zA-Z0-9_-]+','-',current)
  suffix='.json' if is_data else '.txt'
  if is_data:json.loads(body)
  filename=f'{i:02d}-{name}{suffix}'
 else:
  n=re.search(r'sw(\d+)Data',current or '')
  name=labels.get(int(n[1])) if n else None
  filename=f'{i:02d}-{name or "runtime"}.js'
 out=r/'src'/'blocks'/filename
 out.parent.mkdir(parents=True,exist_ok=True)
 out.write_bytes(body.encode('utf-8'))
 key=f'<!-- SWOOSH_BLOCK_{i:03d} -->'
 files.append({'file':out.relative_to(r).as_posix(),'marker':key})
 return opening+key+closing
(r/'src'/'template.html').write_bytes(pattern.sub(rep,raw).encode('utf-8'))
(r/'src'/'bundle.json').write_text(json.dumps({'entry':'dist/SWOOSH-failed-return.html','blocks':files,'original_sha256':hashlib.sha256(raw.encode()).hexdigest()},indent=2)+'\n')
print(f'{len(files)} source blocks extracted')
