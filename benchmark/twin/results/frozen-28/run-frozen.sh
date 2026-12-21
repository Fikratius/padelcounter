#!/bin/bash
# New directory with a copy of the frozen snapshot and the two masked inputs.
set -euo pipefail
E=$(cd "$1" && pwd)
P=$2  # absolute path of the Python interpreter
cd "$E"
shasum -a 256 -c frozen.sha256
test ! -e prediction.sha256
test ! -e game28.refined.pred.json
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
cd snapshot
verify_snapshot() {
  "$P" - "$E/frozen.json" <<'PY'
import hashlib,sys,json
from pathlib import Path
entries=json.load(open(sys.argv[1]))['sha256']
for name,sha in entries.items():
 if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=sha:
  raise SystemExit('changed input '+name)
print('Verified frozen files:',len(entries))
PY
}
verify_snapshot
echo 'Recovering masked scene'
"$P" -u -m benchmark.twin.recover_serves "$E/input/visual.json" "$E/input/visual.scene.json" \
 "$E/input/game28.enhanced.people.json" "$E/input/game28.scene.json" "$E/recovery.json" --returns
echo 'Rendering four streams'
"$P" -u -m benchmark.twin.pari "$E/rendered/game28" --scene "$E/input/game28.scene.json" \
 --people "$E/input/game28.enhanced.people.json" --mount 1 --workers 2
mkdir "$E/game28"
for name in C1.mp4 C2.mp4 C3.mp4 C4.mp4 clock.json video.json; do
  ln "$E/rendered/game28/$name" "$E/game28/$name"
done
test ! -e "$E/game28/truth.json"
echo 'Decoding the four MP4 files'
"$P" -u -m benchmark.twin.detector "$E/game28" ball/ball.pt "$E/game28-cnn.jsonl" --feet "$E/game28-feet.json"
"$P" -u -m benchmark.twin.reacquire "$E/game28" "$E/game28-cnn.jsonl" "$E/game28-tracks.jsonl"
verify_snapshot
echo 'Scoring 2.8'
for mode in refined strict; do
  opts=()
  if [ "$mode" = strict ]; then opts+=(--defer-low); fi
  node benchmark/twin/replay.js "$E/game28" "$E/game28-tracks.jsonl" 4087 "$E/game28.$mode.pred.json" \
    --feet "$E/game28-feet.json" --near-team 0 --calibration calibration.json --mono-net --departures ${opts[@]+"${opts[@]}"}
done
cd "$E"
shasum -a 256 game28.refined.pred.json game28.strict.pred.json > prediction.sha256
chmod 444 game28.refined.pred.json game28.strict.pred.json prediction.sha256
cat prediction.sha256
