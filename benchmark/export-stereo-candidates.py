"""Export unlabelled candidate frames for the unified offline SWOOSH panel.
Usage: python3 benchmark/export-stereo-candidates.py ARCHIVE_PILOT CLIP_ID OUTPUT.json
Uses archived offsets and 3-frame two-sided motion support, not manual labels.
"""
import argparse,json
from pathlib import Path
from stereo_mht import generate
p=argparse.ArgumentParser()
p.add_argument('archive');p.add_argument('clip',type=int);p.add_argument('output',type=Path)
a=p.parse_args()
_,frames,stats=generate(a.archive,str(a.clip),cap=8,motion=True)
a.output.write_text(json.dumps({'clipId':a.clip,'sourceDelay':.08,'frames':frames,'source':'archive_motion_ranked_stereo','stats':stats},ensure_ascii=False),encoding='utf-8')
