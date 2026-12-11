const {ctx}=require('../packets-real10.js'),fs=require('fs'),vm=require('vm');
const old=fs.readFileSync('SWOOSH-PadelVic-real-match.html','utf8').match(/<script>([\s\S]*?)<\/script>/)[1];
const a=old.indexOf('function refereeObservationOnly('),b=old.indexOf('const clearReplay=',a);
const core=fs.readFileSync('real11/core.js','utf8');
vm.runInContext(old.slice(a,b).replace('context.nativeTrack??reconstruction','context.pairStereo11??context.nativeTrack??reconstruction')+core+fs.readFileSync('real14/layout.js','utf8')+core.slice(core.indexOf('function packets11')).replace('packets11(data,r,baseline=.12)','packets14(data,r,baseline=.12,yaw=25)').replace('makeSwoosh11(baseline)','makeSwoosh14(baseline,yaw)'),ctx);
const project=vm.runInContext('packets14',ctx),judge=vm.runInContext('judgeSwoosh11',ctx), geo=vm.runInContext(`(points,yaw)=>{
 const cams=makeSwoosh14(.12,yaw);
 let any=0,both=0;
 for(const p of points){
  const q=V(p[1]-10,p[0]-5,p[2]);
  const v=cams.filter(c=>c.s===Math.sign(q.x)&&observe(c,q,[]).ok).length;
  if(v)any++;if(v===2)both++;
 }
 return {n:points.length,any,both};
}`,ctx);
const refined=require('../real13/audit.json'), player=require('../real12/positions.json'), oldResult=require('../real12/replay.json');
const movies=[require('../track1.json'),require('../bulk/track.json'),require('../real10/full/track-54.json')];
const coreCases=refined.filter(r=>[12,20].includes(r.id)).flatMap(x=>x.recovered.map(o=>o.xyz));
const rules=[];
for(const yaw of [0,8,12,16,20,25,30,34,40,45]){
 const dev=oldResult.rows.filter(r=>r.modes['0.12'].tested);
 const rows=dev.map(r=>{
   const m=movies[r.id<=2?0:r.id<=20?1:2];
   const p=project({tracks:m.tracks.filter(o=>o.frame>=r.startframe&&o.frame<=r.endframe),positions:player},r,.12,yaw);
   const v=judge(p.frames,p.cams); return {id:r.id,any:p.any,both:p.both,decision:v.decision};
 });
 const net=geo(coreCases,yaw);
 const pool=movies.flatMap((m,i)=>m.tracks.filter(x=>i===0?x.frame<=1851:i===1?x.frame>1851&&x.frame<17840:x.frame>=17840)).map(o=>o.xyz);
 const far=geo(pool.filter(o=>Math.abs(o[1]-10)>5),yaw);
 rules.push({yaw,any:rows.reduce((s,o)=>s+o.any,0),both:rows.reduce((s,o)=>s+o.both,0),net,far,awards:rows.filter(r=>r.decision).map(r=>[r.id,r.decision.winnerSide])});
}
const base=rules.find(r=>r.yaw===25);
const safe=rules.filter(r=>r.any>=.985*base.any&&r.far.any>=.985*base.far.any);
const picked=safe.sort((a,b)=>(b.both-a.both)|| (b.net.both-a.net.both)||Math.abs(a.yaw-25)-Math.abs(b.yaw-25))[0];
if(require.main===module){
 console.log(rules.map(({yaw,any,both,net,far,awards})=>[yaw,any,both,net.any,net.both,far.any,awards]));
 console.log('locked',picked.yaw);
 fs.writeFileSync('real14/locked-layout.json',JSON.stringify({picked,base,rules,criterion:'Max paired visibility on development only, retain ≥98.5% single-or-better overall and far geometric coverage; no outcome used for tuning.'},null,2));
}
module.exports={ctx,project,judge};
