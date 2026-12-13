import json
from pathlib import Path
import numpy as np
from players import PlayerProposals
cal=json.loads((Path(__file__).resolve().parents[2]/'research/padelvic-pilot/calibration.json').read_text())
d=PlayerProposals(cal[0])
p=d.detect(np.zeros((810,1500,3),np.uint8))
assert isinstance(p,list)
print('PLAYER_HOG_SMOKE '+json.dumps({'blank_frame_proposals':len(p),'tested':True}))
