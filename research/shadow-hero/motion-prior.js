/* Shadow Hero V0.4: heuristic limb hypotheses and offline temporal path. */
const MotionPrior = (function MotionPrior(B,A){
const cams=B.cameras(),map=Object.fromEntries(cams.map(c=>[c.id,c])),limbs=[["ls","le","lw",.29,.26,15,180],["rs","re","rw",.29,.26,15,180],["lh","lk","la",.46,.43,35,180],["rh","rk","ra",.46,.43,35,180]];
const sub=(a,b)=>a.map((v,i)=>v-b[i]),add=(a,b)=>a.map((v,i)=>v+b[i]),mul=(a,k)=>a.map(v=>v*k),norm=a=>Math.hypot(...a),dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0),sq=x=>x*x,avg=a=>a.length?a.reduce((s,x)=>s+x,0)/a.length:null;
function angle(a,b,c){const u=sub(a,b),v=sub(c,b),l=norm(u)*norm(v);return l>1e-8?Math.acos(Math.max(-1,Math.min(1,dot(u,v)/l)))*180/Math.PI:null}
function rayPoint(obs,depth){const ps=[];for(const o of obs||[]){const c=map[o.id];if(!c)continue;const r=B.ray(c,o),t=(depth-c.origin[0])/r[0];if(t>0&&Number.isFinite(t))ps.push(add(c.origin,mul(r,t)))}return ps.length?mul(ps.reduce(add,[0,0,0]),1/ps.length):null}
function reproj(p,obs){let cost=0;for(const o of obs||[]){const c=map[o.id];if(!c)continue;const q=B.project(c,p);cost+=q?Math.min(25,(sq(q.u-o.u)+sq(q.v-o.v))/4):25}return cost}
function candidates(row,fit,limb,options){
 const [j,m,e,l1,l2,min,max]=limb,anchor=fit.joints[j]?.xyz,mid=fit.joints[m]?.xyz,end=fit.joints[e]?.xyz;
 if(!anchor||!mid||!end)return [];
 const om=row.observations[m]||[],oe=row.observations[e]||[],scale=options.scale??1,grounded=row.grounded===true&&e.endsWith("a");
 const pts=(obs,p)=>{const a=[p];if(obs.length)for(let k=-5;k<=5;k++){const q=rayPoint(obs,anchor[0]+k*.10*scale);if(q)a.push(q)}return a};
 const mm=pts(om,mid),ee=pts(oe,end),out=[];
 for(const p of mm)for(const q of ee){const theta=angle(anchor,p,q);if(theta===null||theta<min||theta>max)continue;
 const len1=norm(sub(p,anchor)),len2=norm(sub(q,p));
 const cost=reproj(p,om)+reproj(q,oe)+sq((len1-l1*scale)/.075)+sq((len2-l2*scale)/.075)+(grounded?sq((q[2]-(options.ankleM??.10))/.045):0)+.2*(sq((p[0]-anchor[0])/.4)+sq((q[0]-anchor[0])/.5));
 out.push({p,q,theta,cost,local:[sub(p,anchor),sub(q,anchor)]});
 }
 out.sort((a,b)=>a.cost-b.cost);
 // retain distinct depth/angle alternatives, not simply 12 nearly identical minima
 const keep=[];for(const c of out){if(keep.every(k=>norm(sub(k.p,c.p))+norm(sub(k.q,c.q))>.055)){keep.push(c);if(keep.length===12)break}}
 return keep;
}
function transition(a,b,dt){return .55*(sq(norm(sub(a.local[0],b.local[0]))/(.05+2*dt))+sq(norm(sub(a.local[1],b.local[1]))/(.06+3*dt)))}
function path(states,times){
 const n=states.length,forward=[],back=[],parent=[];if(!n||states.some(x=>!x.length))return [];
 forward[0]=states[0].map(x=>x.cost);parent[0]=states[0].map(()=>-1);
 for(let i=1;i<n;i++){const dt=times[i]-times[i-1];forward[i]=[];parent[i]=[];for(const cur of states[i]){let best=Infinity,idx=-1;for(let j=0;j<states[i-1].length;j++){const v=forward[i-1][j]+transition(states[i-1][j],cur,dt);if(v<best){best=v;idx=j}}forward[i].push(best+cur.cost);parent[i].push(idx)}}
 back[n-1]=states[n-1].map(()=>0);for(let i=n-2;i>=0;i--){const dt=times[i+1]-times[i];back[i]=states[i].map(cur=>Math.min(...states[i+1].map((next,j)=>transition(cur,next,dt)+next.cost+back[i+1][j])))}
 let idx=forward[n-1].indexOf(Math.min(...forward[n-1])),out=[];
 for(let i=n-1;i>=0;i--){const costs=forward[i].map((x,j)=>x+back[i][j]),best=Math.min(...costs),plausible=states[i].filter((_,j)=>costs[j]<=best+3),angles=plausible.map(x=>x.theta);out[i]={...states[i][idx],alternatives:plausible.length,angleSpreadDeg:Math.max(...angles)-Math.min(...angles)};idx=parent[i][idx]}
 return out;
}
function reconstruct(rows,options={}){
 let prev=null,last=-Infinity;const ages={},fits=rows.map(row=>{
 if(!Number.isFinite(row.t)||row.t<=last)throw Error("Non-monotonic time");
 if(row.t-last>.12){prev=null;for(const j of B.names)delete ages[j]}last=row.t;
 for(const j of B.names)if(row.observations[j]?.length)ages[j]=row.t;
 const fit=A.fit(row.observations,prev,{grounded:row.grounded===true,scale:options.scale??1,ankleM:options.ankleM??.10});
 for(const j of B.names)if(fit.joints[j]&&(!Number.isFinite(ages[j])||row.t-ages[j]>.12))delete fit.joints[j];
 prev=fit.status==="experimental"?fit:null;return fit});
 const results=fits.map(f=>({joints:Object.fromEntries(Object.entries(f.joints).map(([j,p])=>[j,{...p,xyz:p.xyz.slice()}])),limbs:{},coachingAllowed:false}));
 for(const limb of limbs){const [j,m,e]=limb,states=rows.map((r,i)=>candidates(r,fits[i],limb,options));let start=0;
 while(start<rows.length){if(!states[start].length){start++;continue}let end=start+1;while(end<rows.length&&states[end].length&&rows[end].t-rows[end-1].t<=.12)end++;
 const p=path(states.slice(start,end),rows.slice(start,end).map(r=>r.t));
 for(let k=0;k<p.length;k++){const i=start+k,c=p[k];for(const [name,xyz] of [[m,c.p],[e,c.q]])results[i].joints[name]={...results[i].joints[name],xyz,source:rows[i].observations[name]?.length?"motion-prior-inferred":"temporal-only",metricValidated:false};results[i].limbs[m]={angleDeg:c.theta,alternatives:c.alternatives,angleSpreadDeg:c.angleSpreadDeg,metricValidated:false}}
 start=end;
 }}
 return {baseline:fits,frames:results};
}
function rng(seed){let s=seed>>>0;return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return (s+.5)/4294967296}}
function run(){const out=[];for(const drop of [0,.15])for(const d of [2,3,5,7,9,10]){const r=rng(12345+100+Math.round(drop*1000)+d),raw=[],newE=[],oldE=[],spread=[],knees=[],oldK=[],wrist=[],oldW=[],root=[],oldRoot=[];let total=0,covered=0,common=0,angleCount=0,ambiguous=0;
for(const side of [-1,1])for(const y of [-3,0,3]){const truth=[],rows=[];for(let i=0;i<60;i++){const ref=B.reference(side,d,y,i);truth.push(ref);rows.push({t:i/50,observations:B.observe(ref,side,1,drop,r,cams),grounded:true})}const rec=reconstruct(rows);
for(let i=0;i<rows.length;i++){const ref=truth[i],a=rec.baseline[i].joints,b=rec.frames[i].joints;
for(const j of B.names){total++;if(b[j])covered++;if(a[j]&&b[j]){common++;oldE.push(norm(sub(a[j].xyz,ref[j])));newE.push(norm(sub(b[j].xyz,ref[j])));if(a.pelvis&&b.pelvis){oldRoot.push(norm(sub(sub(a[j].xyz,a.pelvis.xyz),sub(ref[j],ref.pelvis))));root.push(norm(sub(sub(b[j].xyz,b.pelvis.xyz),sub(ref[j],ref.pelvis))))}if(j==="rw"){oldW.push(norm(sub(a[j].xyz,ref[j])));wrist.push(norm(sub(b[j].xyz,ref[j])))}}}
for(const [j,m,e] of limbs){if(![j,m,e].every(k=>a[k]&&b[k]))continue;const trueA=angle(ref[j],ref[m],ref[e]),aa=angle(a[j].xyz,a[m].xyz,a[e].xyz),bb=angle(b[j].xyz,b[m].xyz,b[e].xyz);if([trueA,aa,bb].some(x=>x===null))continue;
if(m==="re"){raw.push(Math.abs(aa-trueA));newE.length;angleCount++;}
if(m==="re")oldK.push(Math.abs(bb-trueA));
if(m==="lk"||m==="rk")knees.push([Math.abs(aa-trueA),Math.abs(bb-trueA)]);
const q=rec.frames[i].limbs[m];if(q){spread.push(q.angleSpreadDeg);if(q.angleSpreadDeg>20)ambiguous++}
}
}}
out.push({distanceM:d,dropout:drop,coverage:covered/total,commonJoints:common,baselineM:avg(oldE),motionPriorM:avg(newE),baselineRootM:avg(oldRoot),motionPriorRootM:avg(root),baselineElbowDeg:avg(raw),motionPriorElbowDeg:avg(oldK),elbowSamples:angleCount,baselineKneeDeg:avg(knees.map(x=>x[0])),motionPriorKneeDeg:avg(knees.map(x=>x[1])),baselineWristM:avg(oldW),motionPriorWristM:avg(wrist),meanAngleSpreadDeg:avg(spread),ambiguousLimbFraction:spread.length?ambiguous/spread.length:null});
}return {schema:"shadow-motion-prior/0.1",source:"synthetic",rows:out,limitations:["Heuristic candidate lattice, broad angle ranges, first-order continuity; no learned motion prior.","Baseline torso unchanged; generic limb lengths; floor explicitly grounded.","Same synthetic development sequence, no real motion validation; ambiguity spread is not calibrated uncertainty.","Candidate pruning can remove true solution; no coaching enabled."]}}
return {reconstruct,path,candidates,run}
})(typeof module!=='undefined'?require('./human-benchmark.js'):HumanBenchmark,typeof module!=='undefined'?require('./anatomy-lab.js'):AnatomyLab);
if(typeof module!=='undefined'){module.exports=MotionPrior;if(require.main===module)console.log(JSON.stringify(MotionPrior.run(),null,2));}
