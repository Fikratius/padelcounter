"""Reassemble the standalone offline SWOOSH app."""
import argparse,hashlib,json,re
from pathlib import Path
root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser()
p.add_argument('--output',type=Path)
p.add_argument('--verify',action='store_true',help='require byte-for-byte match to the archived release')
a=p.parse_args()
cfg=json.loads((root/'src/bundle.json').read_text())
s=(root/'src/template.html').read_bytes().decode('utf-8')
blocks={b['marker']:(root/b['file']).read_bytes().decode('utf-8') for b in cfg['blocks']}
seen=[]
def replace(m):
 key=m[0]
 if key not in blocks:raise ValueError(f'Unexpected marker {key}')
 seen.append(key)
 return blocks[key]
s=re.sub(r'<!-- SWOOSH_BLOCK_\d+ -->',replace,s)
if len(seen)!=len(blocks) or set(seen)!=set(blocks):raise ValueError('Missing or duplicated source blocks')
out=s.encode('utf-8');sha=hashlib.sha256(out).hexdigest()
if a.verify and sha!=cfg['original_sha256']:raise SystemExit('Reconstructed app differs from the archived release')
dest=a.output or root/cfg['entry']
dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(out)
print(f'{dest.name}: {len(out):,} bytes; sha256 {sha}')
