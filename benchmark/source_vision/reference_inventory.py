"""Inspect the authors' workbook without feeding it into SWOOSH prediction."""
import json,sys,datetime
from pathlib import Path
import openpyxl
def val(x):
    if isinstance(x,(datetime.date,datetime.time,datetime.timedelta)):return str(x)
    return x
def main(src,out):
    w=openpyxl.load_workbook(src,read_only=True,data_only=True)
    report={'source':'author_padelvic_workbook','sheets':[],'rally_rows':[],'complete_score_verified':False}
    for s in w:
        rows=s.iter_rows(values_only=True)
        head=[]
        for i,r in enumerate(rows):
            r=[val(x) for x in r]
            if i<6:head.append(r[:30])
            if s.title.lower()=='plays' and len(r)>2 and isinstance(r[1],(int,float)) and isinstance(r[2],(int,float)):
                report['rally_rows'].append(r)
        report['sheets'].append(dict(name=s.title,rows=s.max_row,columns=s.max_column,first_rows=head))
    rr=report['rally_rows']
    report['rally_count']=len(rr)
    if rr:report['last_end_seconds_assuming_50fps']=max(r[2] for r in rr)/50
    Path(out).write_text(json.dumps(report,ensure_ascii=False,indent=2,default=str))
    print('AUTHOR_INVENTORY '+json.dumps(report,ensure_ascii=False,default=str),flush=True)
if __name__=='__main__':main(*sys.argv[1:3])
