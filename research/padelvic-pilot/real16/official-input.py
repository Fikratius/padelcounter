# Convert independently published point scoreboard states to blind team outcomes.
from pathlib import Path
import json
set1=[
("15-0 15-15 30-15 30-30 40-30 40-40 A-40 40-40 A-40 40-40 A-40 40-40 A-40","1-0"),
("0-15 15-15 30-15 30-30 30-40","1-1"),
("0-15 15-15 15-30 30-30 30-40 40-40 40-A 40-40 40-A","1-2"),
("15-0 15-15 30-15 40-15 40-30 40-40 40-A","1-3"),
("0-15 15-15 30-15 30-30 30-40","1-4"),
("0-15 0-30 15-30 30-30 40-30 40-40 40-A 40-40","2-4"),
("0-15 15-15 30-15 30-30 30-40 40-40 40-A","2-5"),
("0-15 0-30 0-40","2-6")]
set2=[
("0-15 0-30 0-40 15-40","0-1"),
("0-15 0-30 0-40","0-2"),
("0-15 15-15 30-15 30-30 40-30","1-2"),
("15-0 15-15 30-15 30-30 30-40","1-3"),
("0-15 0-30 15-30 15-40","1-4"),
("15-0 15-15 15-30 30-30 30-40 40-40 40-A 40-40 40-A","1-5"),
("0-15 0-30 15-30 15-40","1-6")]
def display(p):
 a,b=p
 if max(p)>=4 and abs(a-b)>=2:return "game"
 if min(p)>=3:
  return "40-40" if a==b else ("A-40" if a>b else "40-A")
 v=['0','15','30','40']
 return f'{v[a]}-{v[b]}'
out=[]; count=0
for si,ss in enumerate([set1,set2]):
 old=[0,0]
 for i,(strings,game) in enumerate(ss):
  states=[]; score=[0,0]
  for expected in strings.split():
   valid=[]
   for team in [0,1]:
    a=score.copy();a[team]+=1
    if display(a)==expected:valid.append((team,a))
   assert len(valid)==1,(si,i,expected,score)
   team,score=valid[0]; states.append({'team':team,'points':score,'expectedLabel':expected})
  g=list(map(int,game.split('-')));team=0 if g[0]>old[0] else 1
  assert g[team]==old[team]+1 and g[1-team]==old[1-team]
  gap=score[team]+1<4 or score[team]+1-score[1-team]<2
  if not gap:states.append({'team':team,'points':[0,0],'expectedLabel':'game'})
  out.append({'set':si+1,'game':i+1,'endGames':g,'points':states,'feedGap':gap,'reportedGameWinner':team})
  if gap:print('Reference feed gap',si+1,i+1,score,team)
  count+=len(states);old=g
source={'matchId':'malaga-2025-w-final','sources':{'results':'https://malagapremierpadel.com/wp-content/uploads/2025/07/WD_20250720.pdf','point_by_point':'https://livepadelscore.com/matches/ortega-icardo-fernandez-gonzalez-3122#point-by-point'},'team':['Ortega / Icardo','Fernández / González'],'score':[[2,6],[1,6]],'knownPoints':count,'complete':not any(g['feedGap'] for g in out),'games':out}
Path('real16/malaga.json').write_text(json.dumps(source,ensure_ascii=False,indent=2))
print(count,len(out))
