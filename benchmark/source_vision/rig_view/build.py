"""Build a self-contained offline visualizer from the sensor diagnostics."""
from pathlib import Path
import json
import math
import sys
import itertools

root = Path(__file__).resolve().parent
path = Path(sys.argv[1]) if len(sys.argv)>1 else root.parent / 'view-data.json'
data = json.loads(path.read_text())
cameras = sorted(data['cameras'], key=lambda c: (not c['mesh'], c['o'][1]))
assert len(cameras)==4 and len({c['id'] for c in cameras})==4
assert [c['mesh'] for c in cameras] == [True,True,False,False]
assert len({math.copysign(1, c['o'][0]) for c in cameras})==1
for c in cameras:
    assert math.copysign(1,c['side']) == math.copysign(1,c['f'][0])
    assert len(c['o'])==3 and len(c['f'])==3 and len(c['r'])==3
    assert (c['f'][0]*c['o'][0]<0)==c['mesh']
    assert abs(c['o'][2]-.76)<1e-6 and abs(abs(c['o'][1])-.06)<1e-6
    assert abs(abs(c['o'][0])-(.015 if c['mesh'] else .075))<1e-6
rows = []
for t,xyz,people,obs in data['rows']:
    assert math.isfinite(t) and (not rows or t>rows[-1][0])
    assert xyz is None or len(xyz)==3 and all(map(math.isfinite,xyz))
    assert all(len(p)==2 and all(map(math.isfinite,p)) for p in (people or []))
    compact = []
    for c in cameras:
        hit = obs[c['id']]
        reason=hit['reason']
        if reason == 'visible':
            assert 0<=hit['u']<1280 and 0<=hit['v']<800
            compact.append([reason,hit['u'],hit['v']])
        else:
            compact.append([reason])
    rows.append([t,xyz,people or [],compact])
assert len(rows)>2
payload = json.dumps(dict(rows=rows,cameras=cameras,opt=data.get('opt') or {}),
                     ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
template=(root/'player.tpl').read_text()
assert template.count('/*DATA*/')==1
html=template.replace('/*DATA*/',payload)
output = Path(sys.argv[2]) if len(sys.argv)>2 else root / 'index.html'
output.write_text(html)
print(f'{len(rows)} rows at {rows[0][0]}…{rows[-1][0]} s; {len(html)} bytes')
print('counts', {k:sum(1 for r in rows if sum(c[0]=='visible' for c in r[3])==k and r[1]) for k in range(5)})
