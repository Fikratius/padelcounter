"""Reproject and merge dense measured player windows; discard local ID
labels before full replay, since they are not cross-window identity."""
import argparse,gzip,json
from pathlib import Path
from serve_departure_audit import player_rows
from player_window_patch import patch,readrows
def main():
    p=argparse.ArgumentParser()
    for k in ('base','calibration','out'):p.add_argument(k,type=Path)
    p.add_argument('dense',nargs='+',type=Path);a=p.parse_args()
    cal=json.loads(a.calibration.read_text())[0]
    ws=[];summary=[]
    for f in a.dense:
        rows=player_rows([f],cal)
        s,e=rows[0]['t'],rows[-1]['t'];ws.append((s,e,rows))
        summary.append(dict(file=f.name,start=s,end=e,samples=len(rows),formation=sum(len(r['players'])==4 and sum(p['side']==-1 for p in r['players'])==2 for r in rows)))
    merged=patch(readrows(a.base),ws)
    a.out.mkdir(parents=True,exist_ok=True)
    with gzip.open(a.out/'panasonic-players.jsonl.gz','wt') as f:
        for r in merged:f.write(json.dumps(r,allow_nan=False)+'\n')
    q=dict(windows=summary,samples=len(merged),identityCertified=False,scoreEligible=False)
    (a.out/'report.json').write_text(json.dumps(q,indent=2));print(json.dumps(q),flush=True)
if __name__=='__main__':main()
