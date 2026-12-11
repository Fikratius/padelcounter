"""Convert upstream TrackNet-style CSV to the common benchmark schema.
For other models, export original frame IDs and pixel centers with same contract.
Never infer resize scales or clip offsets from ground truth.
"""
import argparse,csv,json,math
from pathlib import Path
def convert(csv_path,*,name,sampled,frame_offset=0,scale_x=1.,scale_y=1.):
    if not name or not all(math.isfinite(x) and x>0 for x in (scale_x,scale_y)):raise ValueError('invalid model name or scale')
    sample_set=set(sampled)
    if len(sample_set)!=len(sampled) or any(not isinstance(i,int) or i<0 for i in sampled):raise ValueError('invalid sample IDs')
    seen=set();rows=[]
    with open(csv_path,newline='',encoding='utf-8-sig') as f:
        reader=csv.DictReader(f)
        if not {'Frame','Visibility','X','Y'}<=set(reader.fieldnames or []):raise ValueError('unexpected CSV schema')
        for r in reader:
            k=int(r['Frame'])+frame_offset
            if k not in sample_set:continue
            if k in seen:raise ValueError('duplicate frame')
            seen.add(k);v=int(r['Visibility'])
            if v not in (0,1):raise ValueError('unknown visibility value')
            if v:
                x=float(r['X'])*scale_x;y=float(r['Y'])*scale_y
                if not (math.isfinite(x) and math.isfinite(y) and 0<=x<1920 and 0<=y<1080):raise ValueError('coordinate outside original frame')
                rows.append({'frame':k,'x':x,'y':y})
    if seen!=sample_set:raise ValueError('CSV does not cover all sampled frames; do not confuse skipped inference with abstention')
    return {'sampled':sampled,'predictions':{name:rows},'conversion':{'frameOffset':frame_offset,'scaleX':scale_x,'scaleY':scale_y}}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('csv',type=Path);p.add_argument('sample_manifest',type=Path);p.add_argument('output',type=Path);p.add_argument('--name',required=True);p.add_argument('--frame-offset',type=int,default=0);p.add_argument('--scale-x',type=float,default=1.);p.add_argument('--scale-y',type=float,default=1.);a=p.parse_args()
    s=json.loads(a.sample_manifest.read_text())['sampled'];r=convert(a.csv,name=a.name,sampled=s,frame_offset=a.frame_offset,scale_x=a.scale_x,scale_y=a.scale_y);a.output.write_text(json.dumps(r,indent=2))
