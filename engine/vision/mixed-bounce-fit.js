'use strict';
// Local floor-contact hypothesis fitted to measured bearings, not
// triangulated/predicted positions. No promotion to verified facts.
const {solve}=require('./glass-ray-fit'),{ray,valid}=require('./ray-flight');
const norm=a=>Math.hypot(...a),sub=(a,b)=>a.map((v,i)=>v-b[i]),dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0),R=.0325;
const pos=(f,t,u,arc)=>f.position.map((p,j)=>p+(u-t)*f.velocity[arc][j]-(j===2?4.905*(u-t)**2:0));
function error(f,t,q,arc=q.arc){
 if(!f)return Infinity;
 const d=sub(pos(f,t,q.t,arc),q.r.origin),z=dot(d,q.r.direction);
 return z>.045?norm(d.map((v,j)=>v-z*q.r.direction[j]))/Math.max(.003,z*q.r.angularSigma):Infinity;
}
function fitBounce(rows,{maxGap=.065,pivot=null}={}){
 if(rows.length<9||rows.length>30||rows.at(-1).t-rows[0].t>.52)return null;
 const s=rows[0].rs[0].side;
 if(![-1,1].includes(s)||rows.some((q,i)=>!q.rs.length||q.rs.length>2||q.rs.some(r=>!valid(r)||r.side!==s)||i&&q.t-rows[i-1].t>maxGap))return null;
 const possible=[];
 for(let k=4;k<=rows.length-4;k++){
  const lo=rows[k-1].t,hi=rows[k].t;
  if(pivot!==null&&pivot!==lo&&pivot!==hi)continue;
  if(lo-rows[0].t<.055||rows.at(-1).t-hi<.055)continue;
  const ss=rows.flatMap((q,i)=>q.rs.map(r=>({t:q.t,arc:+(i>=k),r:ray(r),i})));
  const train=ss.filter(q=>q.i%4!==1),test=ss.filter(q=>q.i%4===1);
  if(![0,1].every(a=>new Set(train.filter(q=>q.arc===a).map(q=>q.t)).size>=3&&test.some(q=>q.arc===a)))continue;
  const mid=(lo+hi)/2,free=solve(train,mid,null,false);
  const divisions=pivot===null?4:Math.min(32,Math.ceil((hi-lo)/.0015));
  for(let n=0;n<=divisions;n++){
   const t=lo+(hi-lo)*n/divisions,f=solve(train,t,{axis:2,p:R},true);
   if(!f||f.sigma>.15||f.chi>2.5||f.peak>4)continue;
   const [u,v]=f.velocity,p=f.position;
   if(u[2]>-1||v[2]<.5||-v[2]/u[2]>1.05||norm(u)>35||norm(v)>35||Math.hypot(u[0]-v[0],u[1]-v[1])>2.5)continue;
   if(p[0]<.25||p[0]>9.75||p[1]<.25||p[1]>19.75||Math.abs(p[1]-10)<.25||Math.sign(p[1]-10)!==s)continue;
   if(f.points.some(p=>p[2]<-.025||p[0]<0||p[0]>10||p[1]<0||p[1]>20||Math.sign(p[1]-10)!==s))continue;
   const rms=Math.sqrt(test.reduce((a,q)=>a+error(f,t,q)**2,0)/test.length);
   if(rms>2.5||!free||free.cost-f.cost<15)continue;
   const alt=solve(train,t,null,true);
   if(alt&&alt.cost<f.cost-10)continue;
   possible.push({t,side:s,xyz:p,preVelocity:u,postVelocity:v,readyAt:Math.max(...rows.map(q=>q.readyAt)),sigma:f.sigma,holdoutRms:rms,cost:f.cost,observationIds:ss.map(q=>q.r.observationId).filter(x=>typeof x==='string'&&x),first:rows[0].t,last:rows.at(-1).t,monoFrames:rows.filter(q=>q.rs.length===1).length,confirmed:false,scoreEligible:false});
  }
 }
 if(!possible.length)return null;
 possible.sort((a,b)=>a.cost-b.cost);
 const a=possible[0],near=possible.filter(q=>q.cost<=a.cost+6);
 if(near.some(q=>Math.abs(q.t-a.t)>.035||norm(sub(q.xyz,a.xyz))>.15))return null;
 return a;
}
function joinBounces(a,b,rows,bridge=null){
 if(!a||!b||a.side!==b.side||b.t-a.t<.18||b.t-a.t>2)return null;
 const arc=rows.filter(q=>q.t>a.t+.025&&q.t<b.t-.025);
 if(arc.length<6||arc[0].t-a.t>.085||b.t-arc.at(-1).t>.085||arc.some(q=>q.rs.some(r=>r.side!==a.side)))return null;
 const gaps=arc.filter((q,i)=>i&&q.t-arc[i-1].t>.065);
 if(gaps.length){
  if(gaps.length!==1||!bridge||bridge.side!==a.side||bridge.readyAt>b.readyAt||
     bridge.from!==arc[arc.indexOf(gaps[0])-1].t||bridge.to!==gaps[0].t||
     bridge.to-bridge.from>.12+1e-8||!bridge.positions.length)return null;
 }
 const dt=b.t-a.t,v=sub(b.xyz,a.xyz).map((x,j)=>x/dt+(j===2?4.905*dt:0));
 if(norm(sub(v,a.postVelocity))>2||norm(sub(v.map((x,j)=>x-(j===2?9.81*dt:0)),b.preVelocity))>2)return null;
 // Check the refit against the independently fitted bounce velocities.
 // Recovered positions cannot contribute to the measured proof count.
 if(gaps.length)for(const p of bridge.positions){
  const d=p.t-a.t;
  if(norm(sub(p.xyz,a.xyz.map((x,j)=>x+d*v[j]-(j===2?4.905*d*d:0))))>.065)return null;
 }
 let max=0;const ids=[];
 for(const q of arc)for(const raw of q.rs){
  const r=ray(raw),d=q.t-a.t,p=a.xyz.map((x,j)=>x+d*v[j]-(j===2?4.905*d*d:0)),delta=sub(p,r.origin),depth=dot(delta,r.direction);
  const residual=norm(delta.map((x,j)=>x-depth*r.direction[j]));
  if(depth<=.045||p[2]<R-.025||residual>.065)return null;
  max=Math.max(max,residual);if(typeof raw.observationId==='string')ids.push(raw.observationId);
 }
 return {kind:'double_bounce_candidate',t:b.t,readyAt:b.readyAt,firstBounce:a,secondBounce:b,conditionalWinnerSide:-b.side,arcObservationIds:ids,arcMaxResidual:max,...(gaps.length?{flightBridge:bridge}:{}),mixedBearingFit:true,confirmed:false,scoreEligible:false,assumptions:['same_ball_unverified','receiving_side_assumed','live_rally_unverified']};
}
function createMixedBounceCues({window=.26,maxGap=.065,allowStereoOnly=false}={}){
 if(!Number.isFinite(window)||window<.26||window>.5||!Number.isFinite(maxGap)||maxGap<.065||maxGap>.1)throw Error("invalid mixed bounce experiment");
 let rows=[],prior=null,last=-Infinity,lastScan=-Infinity,lastBounce=-Infinity;
 const counts={scans:0,bounces:0,doubleBounce:0,gaps:0},events=[];
 function push(f){
  if(!Number.isFinite(f.t)||f.t<=last||!Number.isFinite(f.readyAt)||f.readyAt<f.t)throw Error('invalid mixed bounce clock');last=f.t;
  const rs=(f.candidates??[]).filter(r=>valid(r)&&r.provenance==='input_ray'&&!r.predicted&&Number.isFinite(r.readyAt)&&r.readyAt>=f.t&&r.readyAt<=f.readyAt);
  if(!rs.length||rs.length>2||new Set(rs.map(r=>r.camera)).size!==rs.length||rs.some(r=>r.side!==rs[0].side))return null;
  if(rows.length&&(f.t-rows.at(-1).t>maxGap||rs[0].side!==rows.at(-1).rs[0].side)){rows=[];prior=null;counts.gaps++;}
  rows.push({t:f.t,readyAt:f.readyAt,rs});rows=rows.filter(q=>f.t-q.t<=2.4);
  const w=rows.filter(q=>f.t-q.t<=window+1e-8);
  if(w.length<9||f.t-lastScan<.019||(!allowStereoOnly&&!rows.some(q=>q.rs.length===1)))return null;
  // A floor arc is only searched if bearings point below the camera.
  // Rig directions have the same vertical sign in canonical coords.
  if(!w.every(q=>q.rs.every(r=>r.direction[2]<0)))return null;
  lastScan=f.t;counts.scans++;
  const b=fitBounce(w,{maxGap})??fitBounce(w.filter(q=>f.t-q.t<=.22+1e-8),{maxGap});
  if(!b||b.t-lastBounce<.14)return null;lastBounce=b.t;counts.bounces++;
  const e=joinBounces(prior,b,rows);prior=b;
  if(e){counts.doubleBounce++;events.push(e);prior=null;return e;}
  events.push({kind:'ground_bounce_candidate',...b});return null;
 }
 return {push,report:()=>({counts:{...counts},events:events.slice(),confirmedPoints:0,scoreEligible:false})};
}
module.exports={fitBounce,joinBounces,createMixedBounceCues};
