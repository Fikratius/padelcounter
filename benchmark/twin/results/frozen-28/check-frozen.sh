#!/bin/bash
# Evaluation only. No inputs from here are passed to run-frozen.sh.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
E=$(cd "$1" && pwd)
P=$2
ledger=$3
cd "$E"
shasum -a 256 -c frozen.sha256
shasum -a 256 -c input.sha256
shasum -a 256 -c prediction.sha256
test ! -f game28/truth.json
for variant in refined strict; do
  "$P" snapshot/benchmark/source_vision/check_rig_pari.py "game28.$variant.pred.json" "$ledger" "game28.$variant.check.json"
done
"$P" review28.py "$E"
"$P" - <<'PY'
import json,hashlib
from pathlib import Path
root=Path.cwd()
frozen=json.loads((root/'frozen.json').read_text())
setup=json.loads((root/'setup.json').read_text())
for name,target in frozen['sha256'].items():
    assert hashlib.sha256((root/'snapshot'/name).read_bytes()).hexdigest()==target,name
for mode in ['refined','strict']:
    p=json.loads((root/f'game28.{mode}.pred.json').read_text())
    for k in ('start','end','nearTeam'):
        assert p[k]==setup[k]
    assert p['replay']['departures'] and p['replay']['allowMonoNet']
    assert p['allowLowConfidence']==(mode=='refined')
    assert p['mountSide']==setup['mount']
    assert p['replay']['calibration']==json.loads((root/'snapshot/calibration.json').read_text())
    assert p['ordinaryPointCount']==0 and not p['scoreEligible']
print("Verified",len(frozen['sha256']),"files, interval, team mapping and both configurations")
# The original verification helper lists four older clip names. Register
# the new clip only in this post-processing copy, retaining all assertions.
audit=root/'post'
audit.mkdir(exist_ok=True)
paths=['game28-feet.json','game28-tracks.jsonl','game28.refined.pred.json','game28.refined.check.json']
for name in paths+['snapshot/ball','snapshot/calibration.json','rendered/game28']:
    dst=audit/Path(name).name
    if not dst.exists():
        dst.symlink_to(root/name)
code=(root/'snapshot/benchmark/twin/verify.js').read_text()
assert 'holdout:[4630,1]' in code
code=code.replace('holdout:[4630,1]','holdout:[4630,1],game28:[4087,0]')
code=code.replace("require('./replay')","require('../snapshot/benchmark/twin/replay')")
code=code.replace("require('../../engine/","require('../snapshot/engine/")
(audit/'verify28.js').write_text(code)
PY
node post/verify28.js "$E/post" game28 --departures
cp post/game28.verification.json .
node audit28.js "$E"
"$P" review28.py "$E"
node check-review.js review.html
cd snapshot
"$P" - "$E" <<'PY'
from pathlib import Path
import json,sys
from benchmark.twin.audit import pari_report
D=Path(sys.argv[1])
a=pari_report(D/'post','game28','.refined')
(D/'game28-pixels.json').write_text(json.dumps(a,indent=2)+'\n')
print({k:v for k,v in a.items() if not isinstance(v,(list,dict))})
PY
