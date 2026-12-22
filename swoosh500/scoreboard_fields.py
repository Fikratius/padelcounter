"""Decode OCR tokens using explicitly calibrated field rectangles in OCR coordinates."""
FIELDS=('sets_top','sets_bottom','games_top','games_bottom','points_top','points_bottom')
def decode(observations,layout):
    if set(layout)!=set(FIELDS):raise ValueError('six calibrated fields required')
    rows=[]
    for obs in observations:
        values={};conf=[]
        for field in FIELDS:
            x,y,w,h=layout[field];matches=[]
            for token in obs['tokens']:
                a,b,c,d=token['box'];v=token['text'].strip().upper()
                if x<=a+c/2<x+w and y<=b+d/2<y+h and (v.isascii() and v.isdigit() or field.startswith('points') and v=='AD'):
                    matches.append((v,token['confidence']))
            if len(matches)==1:
                v,q=matches[0];values[field]=v if field.startswith('points') else int(v);conf.append(q)
        state=tuple(tuple(values[f'{group}_{side}'] for side in ('top','bottom')) for group in ('sets','games','points')) if len(values)==6 else None
        rows.append(dict(t=obs['t'],state=state,confidence=min(conf) if state else 0))
    return rows
