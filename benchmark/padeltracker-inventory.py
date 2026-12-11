"""Inventory original PadelTracker100 ball labels; verify IDs before inference.
Never infer negatives from missing annotation or assume sample frame alignment.
"""
import argparse,hashlib,json,math,zipfile
from pathlib import Path
from collections import Counter

def inventory(archive):
    rows=[]
    with zipfile.ZipFile(archive) as z:
        for i in z.infolist():
            if not i.filename.lower().endswith('_ball.json'):continue
            raw=z.read(i);d=json.loads(raw)
            row={'member':i.filename,'sha256':hashlib.sha256(raw).hexdigest(),'keys':list(d) if isinstance(d,dict) else None}
            if not isinstance(d,dict) or not {'images','annotations','categories'}<=d.keys():
                row.update(status='unrecognized_schema');rows.append(row);continue
            ids=[x['id'] for x in d['images']]
            categories=[{'id':c['id'],'name':c['name']} for c in d['categories']]
            balls={c['id'] for c in categories if c['name'].strip().lower() in {'ball','sports ball','padel ball','tennis ball'}}
            anns=[a for a in d['annotations'] if a['category_id'] in balls]
            counts=Counter(a['image_id'] for a in anns)
            row.update(status='coco_inventory',images=len(ids),imageIdMin=min(ids) if ids else None,imageIdMax=max(ids) if ids else None,duplicateImages=len(ids)-len(set(ids)),categories=categories,ballAnnotations=len(anns),positiveFrames=len(counts),duplicateBallFrames=sum(n>1 for n in counts.values()),unknownAnnotationFrames=len(set(counts)-set(ids)),imageExamples=d['images'][:3],annotationExamples=anns[:2],dimensionCounts={str(k):v for k,v in Counter((x.get('width'),x.get('height')) for x in d['images']).items()})
            rows.append(row)
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    result={'rows':inventory(a.archive),'limitations':['Label inventory only. No detector inference.','Missing ball annotation is not automatically a negative.']}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2));print('PADEL_LABELS '+json.dumps(result))
