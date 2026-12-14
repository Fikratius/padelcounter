/* Shadow Hero V0.6: sequence-level root and learned anatomical fusion. */
const SequenceFusion = (function SequenceFusion(B,N,A){
 const cams=B.cameras(),map=Object.fromEntries(cams.map(c=>[c.id,c])),names=B.names;
 const add=(a,b)=>a.map((v,i)=>v+b[i]),sub=(a,b)=>a.map((v,i)=>v-b[i]),mul=(a,k)=>a.map(v=>v*k),dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0),norm=a=>Math.hypot(...a),mean=a=>a.length?a.reduce((s,v)=>s+v,0)/a.length:null;
 const median=a=>{if(!a.length)return null;const v=a.slice().sort((x,y)=>x-y),m=v.length>>1;return v.length%2?v[m]:(v[m-1]+v[m])/2};
 function validateProfile(p){if(!p||!["virtual-calibration","independent-measurement"].includes(p.source)||!Number.isFinite(p.legLengthM)||p.legLengthM<.35||p.legLengthM>1.3)throw Error("Invalid subject profile");for(const [a,b] of A.edges){if((a==="ls"&&b==="rs")||(a==="lh"&&b==="rh"))continue;const l=p.segmentLengths?.[a+":"+b];if(!Number.isFinite(l)||l<.015||l>1)throw Error("Missing or invalid personal segment "+a+":"+b)}return p}
 function atDepth(o,x){const c=map[o.id];if(!c)return null;const r=B.ray(c,o),t=(x-c.origin[0])/r[0];return t>0&&Number.isFinite(t)?add(c.origin,mul(r,t)):null}
 function roots(rows){
 const stereo=rows.map(r=>B.reconstruct(r.observations.pelvis||[])),out=[];
 for(let i=0;i<rows.length;i++){const t=rows[i].t,os=rows[i].observations.pelvis||[],side=os.length?map[os[0].id]?.side:null;
 if(!side){out.push(null);continue}
 const near=[];for(let k=Math.max(0,i-15);k<=Math.min(rows.length-1,i+15);k++){if(Math.abs(rows[k].t-t)>.5)continue;const p=stereo[k]?.xyz;if(p&&p[0]*side>.2&&p[0]*side<25)near.push({t:rows[k].t-t,x:p[0]})}
 if(near.length<3||!near.some(p=>Math.abs(p.t)<=.12)){out.push(null);continue}
 // Median pairwise slopes, then robust intercept. This is offline and local.
 const slopes=[];for(let a=0;a<near.length;a++)for(let b=a+1;b<near.length;b++){const dt=near[b].t-near[a].t;if(dt>.10)slopes.push((near[b].x-near[a].x)/dt)}
 const slope=Math.max(-8,Math.min(8,median(slopes)??0)),x=median(near.map(p=>p.x-slope*p.t));
 if(x*side<.2||x*side>10.8){out.push(null);continue}
 const ps=os.map(o=>atDepth(o,x)).filter(Boolean);out.push(ps.length?{xyz:mul(ps.reduce(add,[0,0,0]),1/ps.length),support:near.length,depthMad:median(near.map(p=>Math.abs(p.x-(x+slope*p.t))))}:null);
 }return out
 }
 function planePoint(row,root,c,j){const os=row.observations[j]||[],z=dot(sub(root,c.origin),c.f),ps=os.flatMap(o=>{const cam=map[o.id];if(!cam)return [];const ray=B.ray(cam,o),den=dot(ray,c.f),t=(z-dot(sub(cam.origin,c.origin),c.f))/den;return t>0&&Number.isFinite(t)?[add(cam.origin,mul(ray,t))]:[]});return ps.length?mul(ps.reduce(add,[0,0,0]),1/ps.length):null}
 function prior(rows,rr,i,profile,model){
 if(i<1||i>=rows.length-1||!rr[i-1]||!rr[i]||!rr[i+1])return null;
 const side=Math.sign(rr[i].xyz[0]),c=cams.filter(c=>c.side===side).sort((a,b)=>Math.abs(dot(sub(rr[i].xyz,a.origin),a.r))-Math.abs(dot(sub(rr[i].xyz,b.origin),b.r)))[0],L=profile.legLengthM;
 if(!c||rows[i+1].t-rows[i-1].t>.12)return null;
 const xyz=[i-1,i,i+1].map(k=>names.map(j=>planePoint(rows[k],rr[k].xyz,c,j)));
 // Interpolate at most one absent window sample per joint, never invent a fully absent trajectory.
 const features=xyz.map((f,k)=>f.map(p=>p?sub(p,rr[i+k-1].xyz):null));let missing=0;
 for(let j=0;j<names.length;j++)for(let k=0;k<3;k++)if(!features[k][j]){const available=features.map(f=>f[j]).filter(Boolean);if(available.length<2)return null;features[k][j]=mul(available.reduce(add,[0,0,0]),1/available.length);missing++}
 const x=features.flatMap(f=>f.flatMap(p=>[dot(sub(p,f[0]),c.r)/L,(p[2]-f[0][2])/L])),depth=N.predict(model,x),learned={};
 for(let j=0;j<names.length;j++){const p=xyz[1][j]??add(rr[i].xyz,features[1][j]),offset=depth[j]*L;
 // Reposition along observed ray if present; for absent center use temporary relative estimate.
 const d=sub(p,c.origin),den=dot(d,c.f),q=den>0?add(c.origin,mul(d,(den+offset)/den)):p;
 learned[names[j]]={xyz:q,metricValidated:false};
 }return {learned,missing}
 }
 function fit(rows,profile,model,options={}){validateProfile(profile);if(rows.some((r,i)=>!Number.isFinite(r.t)||(i&&r.t<=rows[i-1].t)))throw Error("Invalid timestamps");
 const rr=roots(rows),result=[];let prev=null,last=-Infinity;const age={};
 for(let i=0;i<rows.length;i++){const row=rows[i];if(row.t-last>.12){prev=null;for(const j of names)delete age[j]}last=row.t;
 for(const j of names)if(row.observations[j]?.length)age[j]=row.t;
 const p=options.disableLearned?null:prior(rows,rr,i,profile,model),r=rr[i];if(!r){prev=null;result.push({joints:{},status:"unavailable",prior:false,coachingAllowed:false});continue}
 const out=A.fit(row.observations,prev,{rootDepth:r.xyz[0],segmentLengths:options.genericAnatomy?undefined:profile.segmentLengths,learned:p?.learned,learnedWeight:.18,temporal:.025,grounded:row.grounded===true,ankleM:profile.ankleM??.10});
 for(const j of names)if(out.joints[j]&&(!Number.isFinite(age[j])||row.t-age[j]>.12))delete out.joints[j];
 prev=out.status==="experimental"?out:null;result.push({...out,prior:!!p,root:r,coachingAllowed:false});
 }return result
 }
 function angle(a,b,c){const u=sub(a,b),v=sub(c,b),l=norm(u)*norm(v);return l>1e-8?Math.acos(Math.max(-1,Math.min(1,dot(u,v)/l)))*180/Math.PI:null}
 function rng(seed){let s=seed>>>0;return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return(s+.5)/4294967296}}
 function run(clips,model){const report=[];for(const clip of clips)for(const d of [3,5,7,9])for(const drop of [0,.15]){
 const L=.8,profile={source:"virtual-calibration",legLengthM:L,segmentLengths:Object.fromEntries(Object.entries(clip.profile).map(([k,v])=>[k,v*L]))};
 const e={rawRoot:[],stableRoot:[],oldAbs:[],newAbs:[],oldLocal:[],newLocal:[],oldElbow:[],newElbow:[],oldBone:[],newBone:[]};let frames=0,accepted=0,withPrior=0,common=0,covered=0,rootCommon=0;
 const r=rng(7744+d+Math.round(drop*100));
 for(const yaw of [0,90]){const a=yaw*Math.PI/180,cs=Math.cos(a),sn=Math.sin(a);
 // Recorded local mocap; injected moving court path. First ~12s max per yaw.
 const source=clip.frames.slice(0,360),refs=source.map((f,i)=>Object.fromEntries(names.map((j,k)=>{const [x,y,z]=f[k],t=i*clip.frameTime;return[j,[d+.45*Math.sin(t*1.6)+(-x*sn+z*cs)*L,.5*Math.sin(t*.8)+(x*cs+z*sn)*L,.95+y*L]]})));
 const rows=refs.map((p,i)=>({t:i*clip.frameTime,observations:B.observe(p,1,1,drop,r,cams),grounded:false}));
 const fitrows=fit(rows,profile,model);let prev=null;
 for(let i=0;i<rows.length;i++){const old=A.fit(rows[i].observations,prev,{grounded:false});prev=old.status==="experimental"?old:null;
 const neo=fitrows[i],gt=refs[i],aa=old.joints,bb=neo.joints;frames++;if(neo.status==="experimental")accepted++;if(neo.prior)withPrior++;
 const raw=B.reconstruct(rows[i].observations.pelvis||[]);
 if(raw&&neo.root){rootCommon++;e.rawRoot.push(norm(sub(raw.xyz,gt.pelvis)));e.stableRoot.push(norm(sub(neo.root.xyz,gt.pelvis)))}
 for(const j of names){if(bb[j])covered++;if(!aa[j]||!bb[j])continue;common++;e.oldAbs.push(norm(sub(aa[j].xyz,gt[j])));e.newAbs.push(norm(sub(bb[j].xyz,gt[j])));if(j!=="pelvis"&&aa.pelvis&&bb.pelvis){const g=sub(gt[j],gt.pelvis);e.oldLocal.push(norm(sub(sub(aa[j].xyz,aa.pelvis.xyz),g)));e.newLocal.push(norm(sub(sub(bb[j].xyz,bb.pelvis.xyz),g)))}}
 for(const js of [["ls","le","lw"],["rs","re","rw"]])if(js.every(j=>aa[j]&&bb[j])){const g=angle(...js.map(j=>gt[j])),a=angle(...js.map(j=>aa[j].xyz)),b=angle(...js.map(j=>bb[j].xyz));if([g,a,b].every(v=>v!==null)){e.oldElbow.push(Math.abs(a-g));e.newElbow.push(Math.abs(b-g))}}
 for(const [a,b] of A.edges){const l=profile.segmentLengths[a+":"+b];if(l&&aa[a]&&aa[b]&&bb[a]&&bb[b]){e.oldBone.push(Math.abs(norm(sub(aa[a].xyz,aa[b].xyz))-l));e.newBone.push(Math.abs(norm(sub(bb[a].xyz,bb[b].xyz))-l))}}
 }}
 report.push({clip:clip.id,distanceM:d,dropout:drop,frames,accepted,priorFrames:withPrior,coverage:covered/(frames*names.length),commonJoints:common,rootCommon,...Object.fromEntries(Object.entries(e).map(([k,v])=>[k,mean(v)]))});
 }return {schema:"shadow-sequence-fusion/0.1",source:"CMU held-out motion, virtual 2+2 projections and injected court movement",rows:report,limitations:["Same two held-out recording IDs as V0.5, now development data; no independent new subject validation.","Synthetic absolute root path, scale .8m, profile from rest hierarchy; not real court localization or automatic profile calibration.","1px independent noise, 0/15% random independent dropout, no real occlusion or RGB inference.","Offline ±0.5s root filter, requires current pelvis observation and recent stereo support; not causal. Soft prior and generic torso width fallback; no metric confidence or coaching. Comparison against V0.3 on common support."]}}
 return {fit,roots,prior,validateProfile,run}
})(typeof module!=='undefined'?require('./human-benchmark.js'):HumanBenchmark,typeof module!=='undefined'?require('./neural-mocap.js'):NeuralMocap,typeof module!=='undefined'?require('./anatomy-lab.js'):AnatomyLab);
if(typeof module!=='undefined')module.exports=SequenceFusion;
