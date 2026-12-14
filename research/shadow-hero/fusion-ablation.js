/* Frozen-model ablation on previously unused CMU recording IDs. */
const FusionAblation = (function Ablation(B,N,F){
const norm=(a,b)=>Math.hypot(...a.map((v,i)=>v-b[i])),sub=(a,b)=>a.map((v,i)=>v-b[i]),avg=a=>a.length?a.reduce((s,v)=>s+v,0)/a.length:null;
function angle(a,b,c){const u=sub(a,b),v=sub(c,b),l=Math.hypot(...u)*Math.hypot(...v);return l>1e-8?Math.acos(Math.max(-1,Math.min(1,u.reduce((s,x,i)=>s+x*v[i],0)/l)))*180/Math.PI:null}
function rng(seed){let s=seed>>>0;return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return(s+.5)/4294967296}}
function run(clips,model){const report=[];for(const c of clips)for(const d of [3,7,9]){
const L=.8,profile={source:"virtual-calibration",legLengthM:L,segmentLengths:Object.fromEntries(Object.entries(c.profile).map(([k,v])=>[k,v*L]))},modes=[{id:"generic",disableLearned:true,genericAnatomy:true},{id:"personal",disableLearned:true},{id:"full"}],e=Object.fromEntries(modes.map(m=>[m.id,{abs:[],local:[],elbow:[],knee:[]}]));
let frames=0,commonJoints=0,commonAngles=0,priorFrames=0,outputJoints=0;
for(const yaw of [45,135]){const a=yaw*Math.PI/180,cs=Math.cos(a),sn=Math.sin(a),r=rng(633+d+yaw),refs=c.frames.slice(0,240).map((f,i)=>Object.fromEntries(B.names.map((j,k)=>{const [x,y,z]=f[k],t=i*c.frameTime;return [j,[d+.45*Math.sin(t*1.6)+(-x*sn+z*cs)*L,.5*Math.sin(t*.8)+(x*cs+z*sn)*L,.95+y*L]]}))),rows=refs.map((p,i)=>({t:i*c.frameTime,observations:B.observe(p,1,1,.15,r,B.cameras()),grounded:false})),out=modes.map(m=>F.fit(rows,profile,model,m));
for(let i=0;i<rows.length;i++){frames++;if(out[2][i].prior)priorFrames++;outputJoints+=Object.keys(out[2][i].joints).length;const ps=out.map(x=>x[i].joints),gt=refs[i];
for(const j of B.names){if(!ps.every(p=>p[j]&&p.pelvis))continue;commonJoints++;for(let k=0;k<modes.length;k++){const p=ps[k],v=e[modes[k].id];v.abs.push(norm(p[j].xyz,gt[j]));if(j!=="pelvis")v.local.push(norm(sub(p[j].xyz,p.pelvis.xyz),sub(gt[j],gt.pelvis)))}}
for(const js of [["ls","le","lw"],["rs","re","rw"],["lh","lk","la"],["rh","rk","ra"]]){if(!ps.every(p=>js.every(j=>p[j])))continue;const g=angle(...js.map(j=>gt[j])),a=ps.map(p=>angle(...js.map(j=>p[j].xyz)));if(g===null||a.some(v=>v===null))continue;commonAngles++;for(let k=0;k<modes.length;k++)e[modes[k].id][js[1].endsWith("e")?"elbow":"knee"].push(Math.abs(a[k]-g))}
}}
report.push({clip:c.id,distanceM:d,frames,commonJoints,commonAngles,priorFrames,coverage:outputJoints/(frames*16),metrics:Object.fromEntries(modes.map(m=>[m.id,Object.fromEntries(Object.entries(e[m.id]).map(([k,v])=>[k,avg(v)]))]))});
}return {schema:"shadow-fusion-ablation/0.1",source:"new CMU recording IDs with virtual projections",rows:report,limitations:["No real padel, no actual images; injected root path and known rest profile, 1px noise/15% independent dropout.","New recording IDs absent in prior experiments and training; identity independence not guaranteed. No tuning on these results.","Generic anatomy vs personal anatomy vs personal+learned, all same root filter; comparison on intersection of valid joints and angles."]}}
return {run}
})(typeof module!=='undefined'?require('./human-benchmark.js'):HumanBenchmark,typeof module!=='undefined'?require('./neural-mocap.js'):NeuralMocap,typeof module!=='undefined'?require('./sequence-fusion.js'):SequenceFusion);
if(typeof module!=='undefined')module.exports=FusionAblation;
