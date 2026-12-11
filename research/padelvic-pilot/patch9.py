from pathlib import Path
src=Path('SWOOSH-PadelVic-v8.html').read_text()
key='function refereeObservationOnly(frames,cameras){'
assert src.count(key)==1
helpers=['serve9.js','cases9.js']
glass=Path('glass9.js')
if glass.exists():helpers.append(str(glass))
src=src.replace(key,'\n'.join(Path(x).read_text() for x in helpers)+'\nfunction refereeObservationOnly(frames,cameras,context={}){')
src=src.replace(' const hints=[];let decision=null;\n for(let i=0;i<events.length;i++){',''' const serve=serveEvidence9(r,events,{...context,fps});
 const phase=t=>context.phase==='rally'||(serve.openedAt!==null&&t+eps>=serve.openedAt)||(!serve.log.length&&rallyPhaseBefore9(r,t));
 const hints=[];let decision=serve.decision, blockedPhase=false, blockedGlass=false;
 for(let i=0;i<events.length;i++){''')
w='''    if(j>=0&&allAbove&&noUnexplainedTurn(r[j].t,e.t)&&!decision){
      decision={winnerSide:e.side,reason:"Стекло до пола: очко стороне, где был прямой удар в стекло",t:e.t,readyAt:e.at};
      hints.push({t:e.t,at:e.at,label:"Стекло до пола",side:e.side});
    }else hints.push({t:e.t,at:e.at,label:"Стекло видно, порядок контактов не доказан",side:e.side});'''
assert w in src
replacement='''    const glassResult=classifyRearGlassV9({event:e,rebuilt:r,events,turnPoints,frames,cameras,gapLimit});
    if(glassResult.kind==='opponent-glass'&&phase(e.at)&&!decision){
      decision={winnerSide:e.side,kind:'opponent-glass',reason:"После перелёта с другой половины мяч попал прямо в заднее стекло соперников",t:e.t,readyAt:e.at};
      hints.push({t:e.t,at:e.at,label:"Стекло соперника до пола",side:e.side});
    }else {
      if(glassResult.kind==='opponent-glass')blockedPhase=true;
      else if(glassResult.kind==='unknown')blockedGlass=true;
      hints.push({t:e.t,at:e.at,label:glassResult.kind==='opponent-glass'?"Стекло: не подтверждён открытый розыгрыш":glassResult.label,side:e.side});
    }'''
src=src.replace(w,replacement)
start='''   if(priorFloor&&connected(priorFloor.index,e.index)&&noUnexplainedTurn(priorFloor.t,e.t)&&r.slice(priorFloor.index,e.index).every(p=>Math.sign(p.p.x)===e.side)&&!decision){'''
assert start in src
src=src.replace(start,'''   const observedTwo=priorFloor&&connected(priorFloor.index,e.index)&&noUnexplainedTurn(priorFloor.t,e.t)&&r.slice(priorFloor.index,e.index).every(p=>Math.sign(p.p.x)===e.side);
   if(observedTwo&&!phase(e.at))blockedPhase=true;
   if(observedTwo&&phase(e.at)&&!decision){''')
src=src.replace('return {decision,netPhaseUnconfirmed:netCheck.phaseBlocked,','return {decision,serveLog:serve.log,blockedPhase,blockedGlass,netPhaseUnconfirmed:netCheck.phaseBlocked,')
src=src.replace('abstention:decision?null:(netCheck.phaseBlocked?', '''abstention:decision?null:(blockedPhase?"Не подтверждён розыгрыш после подачи":blockedGlass?"Не доказано, что стекло было на стороне соперника":netCheck.phaseBlocked?''')
src=src.replace('function runSyntheticRef(scene,source,mount,fps){','function runSyntheticRef(scene,source,mount,fps,context={}){')
src=src.replace('return refereeObservationOnly(packets,cameras);','return refereeObservationOnly(packets,cameras,context);')
b='runSyntheticRef(s,t=>players(k,t),mount,fps),model='
assert b in src
src=src.replace(b,'runSyntheticRef(s,t=>players(k,t),mount,fps,{phase:"rally"}),model=')
src=src.replace('t=>players(key,t),mount,fps);','t=>players(key,t),mount,fps,key==="match"?{}:{phase:"rally"});')
src=src.replace('runSyntheticRef(x,t=>players("glass",t),"mesh",120);','runSyntheticRef(x,t=>players("glass",t),"mesh",120,{phase:"rally"});')
# Legacy helper fallback until the independent glass implementation is installed.
assert glass.exists()
src=src.replace('<title>SWOOSH v8','<title>SWOOSH v9').replace('К исправлению: SWOOSH v8 · удар в сетку ↓','К проверке: SWOOSH v9 · подача и стекло ↓')
src=src.replace('href="#padelvic">К проверке: SWOOSH v9', 'href="#swoosh9">К проверке: SWOOSH v9',1)
if Path('check9.html').exists():
 src=src.replace('<section id="padelvic"',Path('check9.html').read_text()+'\n<section id="padelvic"',1)
 src=src.replace('SWOOSH v8 · теперь судья проверяет сетку','PadelVic · проверка реального розыгрыша в v9')
 src=src.replace("v7: без очка в обеих схемах. v8:", "v7: без очка в обеих схемах. v9:")
 src=src.replace("В v8 появилось одно начисление","В v9 сохраняется одно начисление")
 if Path('audit9.json').exists():
  import re,json
  def attach_audit(m):
   data=json.loads(m[2]); data['v9']={'audit':json.loads(Path('audit9.json').read_text()),'status':'diagnostic; no score reliability claim'}
   return m[1]+json.dumps(data,ensure_ascii=False,separators=(',',':'))+m[3]
  src=re.sub(r'(<script type="application/json" id="pvData">)([^<]+)(</script>)',attach_audit,src,count=1)
  src=src.replace('const comparison=d.v8.audit.find','const comparison=d.v9.audit.find')
 src=src.replace('</body></html>','<script>'+Path('check9.js').read_text()+'</script></body></html>',1)
Path('SWOOSH-PadelVic-v9.html').write_text(src)
