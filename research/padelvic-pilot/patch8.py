from pathlib import Path
src=Path('SWOOSH-PadelVic-v7.html').read_text()
fn=Path('net.js').read_text()
key='function refereeObservationOnly(frames,cameras){'
assert src.count(key)==1
src=src.replace(key,fn+'\n'+key)
key=' return {decision,events:events.map(({type,side,t,at})=>({type,side,t,confirmedAt:at})),hints,frames:frames.length,twoViewFrames:r.length,abstention:decision?null:(r.length<8?'
assert src.count(key)==1
src=src.replace(key,''' const netCheck=netEndFromObservations(frames,cameras,r);
 if(netCheck.decision&&(!decision||netCheck.decision.readyAt<decision.readyAt)){
   decision=netCheck.decision;
   events.push({type:"net",side:-decision.winnerSide,t:decision.t,at:decision.readyAt});
   hints.push({t:decision.t,at:decision.readyAt,label:"Падение на своей стороне после сетки",side:-decision.winnerSide});
 }
 return {decision,netPhaseUnconfirmed:netCheck.phaseBlocked,events:events.map(({type,side,t,at})=>({type,side,t,confirmedAt:at})),hints,frames:frames.length,twoViewFrames:r.length,abstention:decision?null:(netCheck.phaseBlocked?"Похоже на сетку, но не отделена подача от розыгрыша":r.length<8?''')
new=Path('panel8.js')
if new.exists():
 import re,json
 d=json.loads(re.search(r'<script type="application/json" id="pvData">([^<]+)</script>',src).group(1))
 d['v8']={'audit':json.loads(Path('audit8.json').read_text()),'status':'diagnostic; no score reliability claim'}
 d['manualReview']={2:d['manualReview']['2']}
 src=re.sub(r'(<script type="application/json" id="pvData">)[^<]+(</script>)',lambda m:m[1]+json.dumps(d,ensure_ascii=False,separators=(',',':'))+m[2],src,count=1)
 tail=src.rfind("<script>")
 src=src[:tail]+'<script>\n'+new.read_text()+'\n</script></body></html>'
 begin=src.index('<section id="padelvic"')
 end=src.index('</section>',begin)+len('</section>')
 src=src[:begin]+Path('panel8.html').read_text()+src[end:]
 src=src.replace('К новому тесту: PadelVic · 3D по двум реальным видео ↓','К исправлению: SWOOSH v8 · удар в сетку ↓')
 src=src.replace('<title>','<title>SWOOSH v8 · ',1)
Path('SWOOSH-PadelVic-v8.html').write_text(src)
