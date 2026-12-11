const fs=require('fs'),vm=require('vm');
const p='SWOOSH-audit-handoff-and-score.html';
const scripts = [...fs.readFileSync(p,'utf8').matchAll(/<script([^>]*)>([\s\S]*?)<\/script>/g)];
const nodes = new Map(), noop=()=>{};
const leaf = (name)=>({events:{},children:[],width:320,height:200,replaceChildren(){this.children=[]},appendChild(v){this.children.push(v)},id:name,value:'',checked:false,style:{},dataset:{},pause:noop,load:noop,addEventListener(k,v){this.events[k]=v},getContext:()=>new Proxy({}, {get:()=>noop}),querySelectorAll:()=>[],classList:{add:noop,remove:noop,toggle:noop},getBoundingClientRect:()=>({width:800,height:480})});
const doc={createElement:leaf,getElementById(name){if(!nodes.has(name)){const x=leaf(name);x.textContent=scripts.find(a=>a[1].includes('id="'+name+'"'))?.[2]||'';nodes.set(name,x);}return nodes.get(name)},querySelectorAll:()=>[],addEventListener:noop};
const ctx=vm.createContext({document:doc,window:{},console,Math,performance,atob,Uint8Array,TextDecoder,requestAnimationFrame:()=>1,cancelAnimationFrame:noop,Intl,structuredClone,setTimeout,clearTimeout,DataView});
for(const s of scripts)if(!s[1].includes('id='))vm.runInContext(s[2].replace(/setup\(true\);const tests=selfTests\(\);el\("tests"\)\.textContent=.*?;\nwindow.SWOOSH=/s,'window.SWOOSH='),ctx);

const assert=require("node:assert/strict"); const n=x=>doc.getElementById(x);
assert.equal(n('pvSelect').children.length,20);
assert.match(n('pvStamp').textContent,/36.82/);
assert.match(n('pvCounter').textContent,/пока не начислено/);
n('pvRun').events.click(); assert.match(n('pvCounter').textContent,/\+1 дальней паре/); assert.match(n('pvVerdict').textContent,/решение в 37.00/); assert.match(n('pvDetail').textContent,/без очка с линзами на сторонах/);
n('pvMount').value='face';n('pvMount').events.change();assert.match(n('pvCounter').textContent,/не присуждено/);
n('pvMount').value='mesh';n('pvMount').events.change();assert.match(n('pvCounter').textContent,/\+1 дальней паре/);
n('pvNet').events.click();assert.match(n('pvCounter').textContent,/пока не начислено/);
n('pvLob').events.click();assert.match(n('pvStamp').textContent,/29.02/);
n('pvSelect').value='19';n('pvSelect').events.change();n('pvRun').events.click();assert.match(n('pvDetail').textContent,/Диагностика, не зачёт/);
const old=ctx.window.SWOOSH.selfTests();assert.equal(old.filter(t=>t.ok).length,16);
console.log('V8 UI: live scoring, switch mounts, before event, replay and old tests 16/16');
const rowText=()=>n('v9Rows').children.slice(-2).flatMap(tr=>tr.children.map(td=>td.textContent)).join(' ');
assert.match(rowText(),/Без начисления/);
function choose(id){n('v9Case').value=id;n('v9Run').events.click();return rowText();}
assert.match(choose('fault'),/вторая подача · счёт не меняется/);
assert.match(choose('let'),/повтор той же попытки · счёт не меняется/);
assert.match(choose('double'),/Очко стороне \+X/);
assert.match(choose('secondLet'),/Попытка 2: повтор той же попытки.*Попытка 2: двойная ошибка/);
assert.match(choose('directGlass'),/Прямо в заднее стекло|прямо в заднее стекло/);
console.log("v9 UI regressions passed, including live PadelVic and both mounts");
assert.match(n('r10Headline').textContent,/\+1 дальней паре/); assert.match(n('r10Detail').textContent,/96/);
n('r10Verify').events.click();assert.match(n('r10Headline').textContent,/\+1 дальней паре/);
n('r10Point').value='17';n('r10Point').events.change();n('r10Verify').events.click();assert.match(n('r10Headline').textContent,/Без решения/);
n('r10Seek').events.click();assert.match(n('r10VideoMsg').textContent,/Таймкод концовки/);
console.log('Native audit UI makes no substitute match score and recomputes from real-track pixels: OK');

assert.equal(n('sw11Point').children.length,54);
assert.equal(n('sw11Rows').children.length,54);
assert.match(n('sw11Badge').textContent,/из 54 проверены/);
assert.match(n('sw11Headline').textContent,/Отрезок №2 · \+1 дальней паре/);
n('sw11Run').events.click();assert.match(n('sw11Detail').textContent,/начислено в 00:37.00/);
assert.match(n('sw11Handoff').textContent,/Переход/);
n('sw11Baseline').value='0.22';n('sw11Baseline').events.change();
n('sw11Run').events.click();assert.match(n('sw11Headline').textContent,/\+1 дальней паре/);
n('sw11Point').value='12';n('sw11Point').events.change();n('sw11Run').events.click();
assert.match(n('sw11Headline').textContent,/Отрезок №12/);assert.match(n('sw11Detail').textContent,/интерполированы/);
n('sw11Point').value='2';n('sw11Point').events.change();assert.equal(n('sw11Time').disabled,false);
const r=vm.runInContext(`(()=>{
 const d=JSON.parse(document.getElementById('sw11Data').textContent), z=d.rows[1].modes['0.12'], cams=makeSwoosh11(), run=x=>judgeSwoosh11(x,cams);
 const full=run(z.frames);
 const mask=z.frames.map(f=>({...f,observations:f.observations.filter(o=>!['Л1','Л2'].includes(o.id))}));
 const fake=[{t:0,side:-1,p:V(-1.6,0,1.8)},{t:.05,side:-1,p:V(-1.2,0,1.8)},{t:.35,side:1,p:V(1.2,0,1.36)},{t:.4,side:1,p:V(1.6,0,1.182)}];
 const above=handoffs11(fake), below=handoffs11(fake.map(x=>({...x,p:V(x.p.x,x.p.y,x.p.z-1.3)})));
 const legal=d.rows.every(r=>Object.values(r.modes).every(m=>m.frames.every(f=>f.observations.length<=2&&new Set(f.observations.map(o=>o.id[0])).size<=1)));
 return [cams.filter(c=>c.s===-1).length,cams.filter(c=>c.s===1).length,cams.every(c=>c.position.z<TAPE_LOW),full.decision?.winnerSide,run(mask).decision,run(z.frames.filter(f=>f.t<37)).decision,above[0].label,below[0].label,legal];
})()`,ctx);
assert.deepEqual(Array.from(r),[2,2,true,1,null,null,'Согласуется со свободным перелётом','Разрыв между половинами',true]);
console.log('SWOOSH 2+2 OK: 54 rows, compact/reference modes, observed-only, no award before evidence, both near cameras needed, ballistic handoff positive/negative.');

assert.equal(n('sw13Rows').children.length,4);assert.match(n('sw13Badge').textContent,/0 из 4/);
assert.match(n('sw13Finding').textContent,/неподвижным/);
n('sw13Select').value='17';n('sw13Select').events.change();assert.match(n('sw13Sensitivity').textContent,/7 3D-точек/);
n('sw13Shift').value='0'; n('sw13Shift').events.change();assert.match(n('sw13Sensitivity').textContent,/0 3D-точек/);
console.log('Focused audit UI, four cases, synchronization selector and unchanged benchmarks OK');

assert.equal(n('sw14Table').children.length,14);
assert.match(n('sw14Badge').textContent,/14 новых отрезков · 7 отложено/);
n('sw14Pick').value='202';n('sw14Pick').events.change();
assert.match(n('sw14Ref').textContent,/вытянутыми руками/);assert.match(n('sw14Info').textContent,/Отложенная проверка.*Не начислено/);
n('sw14Yaw').value='8';n('sw14Yaw').events.change();assert.match(n('sw14Info').textContent,/обе камеры пары: 6/);
const bench=JSON.parse(n('sw14Data').textContent);
assert.equal(bench.layout.picked.yaw,8);
assert.ok(bench.rows.every(r=>Object.values(r.compare).every(x=>!x.filtered.decision)));
assert.ok(bench.rows.filter(r=>r.split==='holdout').every(r=>r.start>=1200));
console.log('Expanded benchmark: 14 clips, fixed split, angle switch, correct negative case, old regressions OK');

assert.equal(n('sw15Rows').children.length,9);assert.match(n('sw15Badge').textContent,/3 новые концовки.*0 начислено/);
assert.match(n('sw15Detail').textContent,/27 в обеих камерах/);
n('sw15Offset').value='0';n('sw15Offset').events.change();assert.match(n('sw15Detail').textContent,/14 в обеих камерах/);
n('sw15Pick').value='52';n('sw15Pick').events.change();assert.match(n('sw15Text').textContent,/останавливается у сетки/);
n('sw15Pick').value='2';n('sw15Pick').events.change();assert.match(n('sw15Detail').textContent,/дальняя пара/);
const sw15=JSON.parse(n('sw15Data').textContent);
assert.equal(sw15.votes.filter(x=>x.split==='fresh'&&x.answer.decision).length,0);
assert.ok(sw15.votes.filter(x=>x.split==='negative').every(x=>!x.answer.decision));
console.log('SWOOSH labels OK: known positive, three fresh outcomes, two negatives, synchronization and post-roll UI');

assert.equal(n('sw16Rows').children.length,11);assert.match(n('sw16Published').textContent,/105 опубликованных переходов/);
n('sw16Ref').files=[{text:async()=>JSON.stringify({matchId:'same',clockId:'common',complete:true,points:[{t:2,team:0},{t:6,team:1}]})}];
n('sw16Opt').files=[{text:async()=>JSON.stringify({matchId:'same',clockId:'common',events:[{t:2.1,team:0}]})}];
(async()=>{await n('sw16Compare').events.click();assert.match(n('sw16Output').textContent,/Совпало: 1.*Пропуск: 1/);
n('sw16Opt').files=[{text:async()=>JSON.stringify({matchId:'different',clockId:'common',events:[]})}];
await n('sw16Compare').events.click();assert.match(n('sw16Output').textContent,/Different match/);assert.equal(n('sw16Diff').children.length,0);
console.log('Independent comparison UI passed, rejects different match; no official labels reach scorer');
})().catch(err=>{console.error(err);process.exitCode=1;});
assert.match(n('sw17Total').textContent,/45 из 54.*36 смен.*0 согласуются/);
n('sw17Case').value='2';n('sw17Case').events.change();
assert.match(n('sw17Decision').textContent,/Очко: дальняя/);
assert.equal(n('sw17Case').children.length,45);
assert.deepEqual(JSON.parse(n('sw17Data').textContent).counts,{gap_limit:32,direction:1,missing_flanks:3});
const got=vm.runInContext(`(()=>{
 const opt={matchId:'m',clockId:'common',events:[{t:2.1,team:0},{t:4,team:0},{t:6.1,team:1}]};
 const ref={matchId:'m',clockId:'common',complete:true,points:[{t:2,team:0},{t:6,team:1}]};
 const res=compareScore17(opt,ref);
 let refused=0;for(const f of [()=>compareScore17({...opt,matchId:undefined},{...ref,matchId:undefined}),()=>compareScore17(opt,{...ref,points:[]})]){try{f()}catch{refused++;}}
 const fake=[{t:0,side:-1,p:V(-1.6,0,1.8)},{t:.05,side:-1,p:V(-1.2,0,1.8)},{t:.35,side:1,p:V(1.2,0,1.36)},{t:.4,side:1,p:V(1.6,0,1.182)}];
 return [res.pass,res.firstDifference.t,res.firstDifference.status,res.verifiedPrefix,refused,trace17(fake)[0].reason];
})()`,ctx);
assert.deepEqual(Array.from(got),[false,4,'extra',1,2,'ballistic']);
console.log('Handoff diagnostic and first score divergence: OK');
