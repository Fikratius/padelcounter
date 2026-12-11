const {ctx,project,judge}=require('../real14/train-layout.js'),fs=require('fs'),vm=require('vm'),assert=require('node:assert/strict');
vm.runInContext(fs.readFileSync('real16/ledger.js','utf8'),ctx);
const round=vm.runInContext('scorer16',ctx),compare=vm.runInContext('compareOfficial16',ctx);
const d=require('./malaga.json'),out=[];
let n=0, prefix=0, whole=true;
for(const g of d.games){
 let ix=0; const fixture=g.points.map(o=>{
  const t=++ix*4, nearTeam=ix%2;
  return {id:String(ix),matchId:d.matchId,startedAt:t-1,closedAt:t+.4,phase:'complete',nearTeam,mapConfirmed:true,evidence:[{confirmed:true,side:o.team===nearTeam?-1:1,readyAt:t+.1}]};
 });
 const x=round(fixture,{target:20,rule:'advantage',matchId:d.matchId});
 for(let i=0;i<g.points.length;i++){assert.deepEqual(Array.from(x.rows[i].score.points),g.points[i].points);n++;}
 if(whole)prefix+=g.points.length;
 if(g.feedGap)whole=false;
 assert.equal(x.score.games[g.reportedGameWinner],g.feedGap?0:1);
 assert.equal(x.score.assigned,g.points.length);
 out.push({set:g.set,game:g.game,checked:g.points.length,feedGap:g.feedGap});
}
const a=ctx.window.SWOOSH;
const checks=a.selfTests();assert.equal(checks.filter(t=>t.ok).length,16);
const [ref, opt]=[
 {matchId:'fake',clockId:'common-test',complete:true,points:[{t:3,team:0},{t:6,team:1},{t:9,team:0}]},
 {matchId:'fake',clockId:'common-test',events:[{t:3.24,team:0},{t:6.22,team:0},{t:14,team:1}]}
];
const report=compare(opt,ref);
assert.equal(report.counts.correct,1);assert.equal(report.counts.wrong,1);assert.equal(report.counts.missed,1);assert.equal(report.counts.extra,1);
assert.throws(()=>compare(opt,{...ref,matchId:'another'}),/Different match/);
assert.throws(()=>compare(opt,{...ref,clockId:'unsynced'}),/Different match or clock/);
assert.throws(()=>compare(opt,{...ref,complete:false}),/Incomplete/);
assert.equal(compare({...opt,events:[{t:3.24,team:0},{t:3.7,team:0}]},ref).counts.ambiguous,1);
assert.equal(compare({...opt,events:[{t:3.13,team:0}]},{...ref,points:[{t:3,team:0},{t:3.25,team:1}]}).counts.ambiguous,2);
const mk=(id,ct,side,nearTeam=0,phase='complete')=>({id,matchId:'tests',startedAt:ct-3,closedAt:ct,phase,mapConfirmed:true,nearTeam,evidence:side?[{confirmed:true,side,readyAt:ct-.3}]:[]});
const one=mk('p1',6,-1), unresolved=mk('gap',8,0), after=mk('p2',12,1), change=mk('p3',14,1,1);
const result=round([one,one,unresolved,after,change],{matchId:'tests'});
assert.deepEqual(Array.from(result.rows,x=>x.status),['applied','duplicate','review','frozen','frozen']);assert.equal(result.score.assigned,1);
assert.equal(round([change],{matchId:'tests'}).rows[0].team,0);
assert.equal(round([{...one,evidence:[{confirmed:true,side:-1,readyAt:10}]}],{matchId:'tests'}).score.assigned,0);
assert.equal(round([{...one,evidence:[...one.evidence,{confirmed:true,side:1,readyAt:5}]}],{matchId:'tests'}).score.assigned,0);
assert.equal(round([mk('rest',6,0,0,'no_point')],{matchId:'tests'}).fault,null);
assert.equal(round([{...one,mapConfirmed:false}],{matchId:'tests'}).score.assigned,0);
const src=require('../real15/audit.json').votes, previous=require('../real13/audit.json');
const topics=[];
for(const r of src){
 const id=r.label.id, o=r.exposure??{}, variants=r.variants?Object.values(r.variants):null;
 const decisive=variants?variants.map(s=>s.terminal.frames.filter(f=>f.t>=r.label.t[0]&&f.t<=r.label.t[1]).map(f=>f.observations.length)):null;
 let failure;
 if(id===2) failure='control_awarded';
 else if(id===12||id===20)failure='coverage';
 else if(id===36)failure='depth_contact';
 else if(id===52)failure='coverage_then_rule';
 else if(id===22)failure='terminal_tracking';
 else if(r.split==='negative')failure='control_no_point';
 else failure='unresolved';
 topics.push({id,reference:r.label,renderedOutcome:r.answer?.decision??null,
   failure,notes:r.answer?.abstention??null,evidence:{source:o.source??null,any:o.any??null,both:o.both??null,
     pairRange:variants?[Math.min(...variants.map(x=>x.terminal.stats.both)),Math.max(...variants.map(x=>x.terminal.stats.both))]:null,
     decisivePairRange:decisive?[Math.min(...decisive.map(f=>f.filter(n=>n===2).length)),Math.max(...decisive.map(f=>f.filter(n=>n===2).length))]:null,
     floorEventVariants:variants?.filter(x=>x.full.verdict.events.some(e=>e.type==='floor')).length??null}});
}
for(const id of [10,17]){
 const x=previous.find(x=>x.id===id),t=x.trials[String(x.offset)];
 topics.push({id,reference:x.reference,renderedOutcome:t.decision,failure:'terminal_tracking',notes:id===10?'Граница исходного отрезка и неполная концовка':'Виден короткий пролёт, не подтверждён решающий контакт',evidence:{source:t.total,any:t.any,both:t.both,pairRange:null}});
}
const data={padelvic:{matchId:'padelvic-amateur',officialAvailable:false,independentReview:'ручная сверка по двум исходным ракурсам, не официальный протокол',cases:topics},published:{matchId:d.matchId,sources:d.sources,score:d.score,pointsChecked:n,completeGames:out.filter(x=>!x.feedGap).length,
  prefix,completeFeed:d.complete,games:out,opticalReplayAvailable:false},ledgerCheck:result,syntheticAuditCounts:report.counts};
fs.writeFileSync('real16/results.json',JSON.stringify(data,null,2));
console.log(JSON.stringify({n,prefix,completeGames:data.published.completeGames,guards:'passed',physicalE2E:false}));
