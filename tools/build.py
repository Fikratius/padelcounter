"""Reassemble the standalone offline SWOOSH app."""
import argparse,hashlib,json,re
from pathlib import Path
root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser()
p.add_argument('--output',type=Path)
p.add_argument('--verify',action='store_true',help='require byte-for-byte match to the archived release')
p.add_argument('--v2',action='store_true',help='append independent engine and integrated UI; preserve legacy release')
a=p.parse_args()
if a.v2 and a.verify:p.error('--verify checks legacy release only')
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
if a.v2:
 panel=''.join((root/'src/v2'/name).read_text(encoding='utf-8') for name in ['stream.html','panel.html'])
 s=s.replace('<title>SWOOSH 2+2 · Реальный матч PadelVic</title>','<title>SWOOSH · Автоматический счёт</title>')
 if s.count('<main>')!=1 or s.count('</body></html>')!=1:raise ValueError('Unexpected template')
 s=s.replace('<main>','<main>'+panel,1)
 # Scope CommonJS modules: both MHT implementations export createMHT.
 module_paths=sorted((root/'engine').rglob('*.js'))
 factories=[]
 for path in module_paths:
  key=path.relative_to(root).as_posix()
  # Offline archive tools import Node built-ins on load. Keep them out of the browser scorer.
  if key in ('engine/integration/rig-recheck.js','engine/integration/wpt-estimated.js'):continue
  js=path.read_text(encoding='utf-8')
  factories.append(json.dumps(key)+':function(require,module,exports){\n'+js+'\n}')
 loader="""(function(){const factories={"""+',\n'.join(factories)+"""},cache={};
 function load(id){if(!id.endsWith('.js'))id+='.js';if(cache[id])return cache[id].exports;
 if(!factories[id])throw Error('Missing engine module '+id);const m={exports:{}};cache[id]=m;
 factories[id](q=>{if(!q.startsWith('.'))throw Error('External dependency '+q);const parts=id.split('/').slice(0,-1);
 for(const p of q.split('/')){if(p==='..')parts.pop();else if(p!=='.')parts.push(p);}return load(parts.join('/'));},m,m.exports);return m.exports;}
 globalThis.SWOOSHCore=load('engine/index.js');})();"""
 sources=[loader]+[(root/path).read_text(encoding='utf-8') for path in ['research/padelvic-pilot/real14/layout.js','src/v2/panel.js','src/v2/stream.js']]
 s=s.replace('</body></html>','<script>'+'\n'.join(sources)+'</script></body></html>')
out=s.encode('utf-8');sha=hashlib.sha256(out).hexdigest()
if a.verify and sha!=cfg['original_sha256']:raise SystemExit('Reconstructed app differs from the archived release')
dest=a.output or root/('dist/SWOOSH-v2.html' if a.v2 else cfg['entry'])
dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(out)
print(f'{dest.name}: {len(out):,} bytes; sha256 {sha}')
