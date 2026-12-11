const {ctx}=require('../packets-real10.js'),fs=require('fs'),vm=require('vm');
const old=fs.readFileSync('SWOOSH-PadelVic-real-match.html','utf8').match(/<script>([\s\S]*?)<\/script>/)[1];
const a=old.indexOf('function refereeObservationOnly('),b=old.indexOf('const clearReplay=',a);
vm.runInContext(old.slice(a,b).replace('context.nativeTrack??reconstruction','context.pairStereo11??context.nativeTrack??reconstruction')+fs.readFileSync('real11/core.js','utf8'),ctx);
const project=vm.runInContext('packets11',ctx),judge=vm.runInContext('judgeSwoosh11',ctx);
const native=vm.runInContext('refereeObservationOnly',ctx);
const data=require('../bulk/track.json'),players=require('../real12/positions.json'),prior=require('../real12/replay.json');
const focused=require('./refined.json'), ranges={10:[156.8,157.5],12:[195.70,196.84],17:[304.28,305.24],20:[356.42,357.26]};
const ref=require('../real10/reference.json');
const blockers=vm.runInContext(`(points)=>{
 const out={outside:0,mesh:0,bothClear:0};
 for(const o of points){
  const q=V(o.xyz[1]-10,o.xyz[0]-5,o.xyz[2]); 
  const pair=makeSwoosh11(.12).filter(c=>c.s===Math.sign(q.x));
  if(pair.some(c=>{const p=project(c,q);return !p||p.u<0||p.u>1||p.v<0||p.v>1;})) out.outside++;
  else if(pair.some(c=>!observe(c,q,[]).ok))out.mesh++;
  else out.bothClear++;
 }
 return out;
}`,ctx);
const rows=[];
for(const [id,p] of Object.entries(focused)){
 const r=prior.rows.find(r=>r.id===Number(id)),l=ranges[id][0]*50,h=ranges[id][1]*50;
 const plain=prior.rows.find(x=>x.id===r.id).modes['0.12'];
 const prev=data.tracks.filter(x=>x.frame>=r.startframe&&x.frame<=r.endframe);
 const outside=prev.filter(x=>x.frame+1e-4<l||x.frame-1e-4>h);
 const trials={};
 for(const [shift,obs] of Object.entries(p.variants)){
  const chosen=obs.filter(x=>x.accepted);
  const used=chosen.filter(x=>x.frame>=r.startframe&&x.frame<=r.endframe);
  const tracks=outside.concat(used).sort((a,b)=>a.frame-b.frame);
  const replay={...r,rate:25};
  const cam=project({tracks,positions:players},replay,.12);
  const optical=project({tracks:used,positions:players},replay,.12);
  const virtual=judge(cam.frames,cam.cams);
  const diagnostic=project({tracks:chosen,positions:players},{startframe:Math.round(l),endframe:Math.round(h),rate:50},.12);
  trials[shift]={total:chosen.length,geometry:blockers(chosen),within:used.length,outside:chosen.length-used.length,oldDecisive:prev.filter(q=>q.frame>=l&&q.frame<=h).length,newDecisive:optical.source,sourceWithPositions:optical.sourceWithPositions,any:optical.any,both:optical.both,optAny:optical.optAny,optBoth:optical.optBoth,diagnosticSource:diagnostic.source,diagnosticAny:diagnostic.any,diagnosticBoth:diagnostic.both,decision:virtual.decision,events:virtual.events,abstention:virtual.abstention,fullStereo:virtual.twoViewFrames};
 }
 const entry={id:Number(id),range:ranges[id],oldStereo:plain.verdict?.twoViewFrames,oldOutcome:plain.verdict?.decision??null,offset:p.offset,recovered:p.observations.filter(o=>o.accepted),sourcePanasonic:Object.keys(p.panasonic).length,sourceGopro:Object.keys(p.gopro).length,reference:ref[id],trials};
 rows.push(entry);
 console.log(id,JSON.stringify(entry.trials[String(p.offset)]),Object.values(trials).map(x=>[x.any,x.both,x.decision?.winnerSide??null]));
}
fs.writeFileSync('real13/audit.json',JSON.stringify(rows));
