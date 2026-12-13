'use strict';
// Streaming bounded beam tracker. Modes are hypotheses, not observed impacts.
function createMHT({beam=8,history=12,maxCandidates=8,lag=.06,maxGap=.12,margin=.35,minSupport=3,timeGapRetention=false}={}){
 if(!Number.isInteger(beam)||beam<2||beam>64||!Number.isInteger(history)||history<minSupport||history>64||!Number.isInteger(maxCandidates)||maxCandidates<1||maxCandidates>64||!(lag>=0&&lag<maxGap))throw Error('invalid budget');
 const norm=v=>Math.hypot(...v),sub=(a,b)=>a.map((x,i)=>x-b[i]);
 let active=[],last=-Infinity,published=-Infinity,checks=0,peak=0,overflow=0;const modes={initial:0,flight:0,floor:0,net:0,wall:0,possible_racket:0};
 function transition(h,c){
  const a=h.path.at(-1),dt=c.t-a.t;if(dt>maxGap+1e-9)return null;
  const v=sub(c.xyz,a.xyz).map(x=>x/dt);if(norm(v)>45)return null;
  if(!h.v)return {v,dt,mode:'initial',cost:0};
  const d=sub(v,h.v);d[2]+=9.81*(dt+h.dt)/2;const residual=norm(d),acc=residual/((dt+h.dt)/2);
  if(acc<=35)return {v,dt,mode:'flight',cost:acc/70};
  const [x,y,z]=a.xyz,reach=.15+Math.min(1.5,norm(h.v)*(dt+h.dt)/2);
  let mode=null;
  if(z<=reach&&h.v[2]<0&&v[2]>0)mode='floor';
  else if(Math.abs(y-10)<=reach&&z<=1.05&&h.v[1]*v[1]<=0)mode='net';
  else if((Math.min(x,10-x)<=reach&&h.v[0]*v[0]<0)||(Math.min(y,20-y)<=reach&&h.v[1]*v[1]<0))mode='wall';
  else if(z>=.2&&z<=3.5)mode='possible_racket';
  if(!mode||residual>65||h.path.at(-1).mode!=='flight'&&h.path.at(-1).mode!=='initial')return null;
  return {v,dt,mode,cost:mode==='possible_racket'?1.5:1.0};
 }
 function step(f){
  if(!Number.isFinite(f.t)||f.t<=last)throw Error('non-monotonic time');last=f.t;
  const cs=[];for(const c of f.candidates){if(!Array.isArray(c.xyz)||c.xyz.length!==3||!c.xyz.every(Number.isFinite)||c.xyz[0]<-.2||c.xyz[0]>10.2||c.xyz[1]<-.2||c.xyz[1]>20.2||c.xyz[2]<-.05||c.xyz[2]>7||!(c.sep>=0&&c.sep<=.135&&c.score>=.5&&c.smooth>=2))continue;cs.push({...c,t:f.t,frame:f.frame,key:cs.length});if(cs.length>maxCandidates){overflow++;active=[];return null;}}
  const next=[];const q=c=>Math.min(1,c.score)-c.sep;
  for(const h of active){if(f.t-h.path.at(-1).t>maxGap+1e-9)continue;
   for(const c of cs){checks++;const tr=transition(h,c);if(!tr)continue;modes[tr.mode]++;
    const path=[...h.path,{...c,mode:tr.mode,quality:q(c)-tr.cost}].slice(-history);
    next.push({path,v:tr.v,dt:tr.dt,miss:0,score:path.reduce((s,p)=>s+p.quality,0)/path.length+.12*Math.min(path.length,6)});
   }
   if(h.miss<3||timeGapRetention&&f.t-h.path.at(-1).t<=maxGap+1e-9)next.push({...h,miss:h.miss+1,score:h.score-.25});
  }
  for(const c of cs)next.push({path:[{...c,mode:'initial',quality:q(c)}],v:null,dt:null,miss:0,score:q(c)});
  next.sort((a,b)=>b.score-a.score);active=[];
  for(const h of next){if(active.some(k=>k.path.length===h.path.length&&k.path.every((p,i)=>p.t===h.path[i].t&&p.key===h.path[i].key)))continue;active.push(h);if(active.length===beam)break;}
  peak=Math.max(peak,active.length);
  const eligible=active.filter(h=>h.path.length>=minSupport&&h.path.at(-1).t===f.t);
  const best=eligible[0];if(!best)return null;
  const p=best.path.filter(p=>p.t<=f.t-lag+1e-9&&p.t>published).at(-1);if(!p)return null;
  const rivals=eligible.slice(1).filter(h=>{const r=h.path.find(x=>x.t===p.t);return !r||norm(sub(r.xyz,p.xyz))>.12;});
  if(rivals.some(h=>best.score-h.score<margin))return null;
  published=p.t;return {t:p.t,frame:p.frame,xyz:p.xyz,mode:p.mode,readyAt:f.t,support:best.path.length,confirmed:false,source:'mht_v2_candidate'};
 }
 return {step,stats:()=>({checks,peak,overflow,modes:{...modes},retained:active.reduce((s,h)=>s+h.path.length,0)})};
}
function trackHypothesesV2(frames,opts){const m=createMHT(opts),decisions=[];for(const f of frames){const p=m.step(f);if(p)decisions.push(p);}return {decisions,...m.stats(),frames:frames.length};}
// Experimental high-rate configuration; default V2 is unchanged.
function createRateAwareMHT(){return createMHT({history:32,timeGapRetention:true});}
module.exports={createMHT,trackHypothesesV2,createRateAwareMHT};
