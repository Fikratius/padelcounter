const {make,ctx,data}=require('./packets8.js');
const vm=require('vm'),fs=require('fs');
const R=ctx.window.SWOOSH;
const o=vm.runInContext(`(()=>{
 const out={bench:[],matches:[],score:{},designed:[]};
 const simplified=r=>({winner:r.decision?.winnerSide??null,reason:r.decision?.reason??null,events:r.events.map(x=>x.type),hints:r.hints.map(x=>x.label)});
 const classify=(w,e)=>w===null?'no':w===e?'ok':'wrong';
 for(const fps of [50,60,120])for(const mount of ['mesh','face']){
  const b=benchmarkRef(mount,fps);out.bench.push({fps,mount,results:b.rows.map(x=>[x.id,x.outcome,simplified(x.r)])});
 }
 for(const rule of ['advantage','golden'])for(const fps of [60,120])for(const mount of ['mesh','face']){
  const m=makeMatch(42,3,rule), by={};
  for(const x of m.fixtures){
   const r=runSyntheticRef(x,t=>matchPeople(x,t),mount,fps), p=r.decision?(r.decision.winnerSide===1?x.right:1-x.right):null;
   const q=by[x.pattern]??={ok:0,wrong:0,no:0}; q[classify(p,x.winner)]++;
  }
  out.matches.push({rule,fps,mount,points:m.fixtures.length,by,sum:Object.values(by).reduce((a,b)=>({ok:a.ok+b.ok,wrong:a.wrong+b.wrong,no:a.no+b.no}),{ok:0,wrong:0,no:0})});
 }
 const f=(rule,seq,init)=>{const s=newScore(2,rule);if(init)Object.assign(s,init);const log=[];for(const w of seq){const res=applyPoint(s,w);log.push({g:[...s.games],p:[...s.points],point:res.game,sets:[...s.sets],tb:s.tb,winner:s.winner,server:currentServer(s)});}return log;};
 const deuce=[0,1,0,1,0,1];
 out.score.adv=f('advantage',[...deuce,0,1,1,1]);
 out.score.golden=f('golden',[...deuce,1]);
 out.score.star=f('star',[...deuce,0,1,0,1,1]);
 out.score.tb=f('advantage',[0,0],{games:[6,6],points:[6,6],tb:true,tbStart:0});
 out.score.set=f('advantage',[0,0,0,0],{games:[5,4]});
 out.score.alt10=f('advantage',[0],{games:[6,6],points:[6,5],tb:true,tbStart:0,sets:[1,1]});
 out.score.badEvent=f('advantage',[2]);
 const scene=(a,duration)=>({p:a.map(x=>P(...x)),duration:duration??a.at(-1)[0]});
 const cross=[ [0,-5,2.1,1.53],[.30,.9,3.0,1.4],[.59,4.0,5-R,.92],[.84,6.1,3.6,.64],[1.05,7.3,2.8,R],[1.24,8,2.3,.19] ];
 const sOwnGlass=[[0,-2,-1,.95],[.42,-8.4,-.44,1.1],[.51,-10+R,-.34,1.17],[.68,-7.2,-.20,1.26],[1.08,-1.2,.23,1.19],[1.42,3.8,.42,.71],[1.70,7.5,.51,R],[1.85,9,.54,.24]];
 const sOwnFloor=[[0,-4,0,1],[.25,-2.2,0,R],[.45,-1.0,0,.4],[.63,.65,0,.90],[.9,3.8,0,.62],[1.14,6,0,R],[1.34,8,0,.22]];
 const unchanged=scenarios.clear.p.map(q=>[q.t,q.p.x,q.p.y,q.p.z]);
 const cases=[
 ['sideGlassOrFenceBeforeFloor',scene(cross),1],
 ['ownGlassThenLegal',scene(sOwnGlass),null],
 ['ownFloorAfterRacket',scene(sOwnFloor),1],
 ['onlyFirstFloor',scene(unchanged.slice(0,5)),null],
 ['hiddenSecondBounce',{...scenarios.clear,hidden:[[1.13,1.46]]},null],
 ['briefOcclusionBeforeDoubleBounce',{...scenarios.clear,hidden:[[.98,1.10]]},null]
 ];
 for(const [id,s,w] of cases){
  for(const m of ['mesh','face']){
   const r=runSyntheticRef(s,()=>[],m,120);out.designed.push({id,m,target:w,...simplified(r)});
  }
 }
 return out;
})()`,ctx);
o.real=JSON.parse(fs.readFileSync('audit8.json'));
fs.writeFileSync('coverage-results.json',JSON.stringify(o,null,2));
console.log(JSON.stringify({bench:o.bench.map(b=>[b.fps,b.mount,b.results.map(([n,s])=>[n,s])]),matches:o.matches,designed:o.designed,score:o.score},null,1));
