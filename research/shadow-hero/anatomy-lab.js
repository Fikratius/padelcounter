/* Shadow Hero V0.3: soft anatomical optimization. */
const AnatomyLab = (function AnatomyLab(B){
 const names=B.names,cams=B.cameras(),byId=Object.fromEntries(cams.map(c=>[c.id,c]));
 const add=(a,b)=>a.map((v,i)=>v+b[i]),sub=(a,b)=>a.map((v,i)=>v-b[i]),mul=(a,k)=>a.map(v=>v*k),dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0),norm=a=>Math.hypot(...a),avg=a=>a.length?a.reduce((s,v)=>s+v,0)/a.length:null;
 // Generic adult lengths, metres; supplied independently from benchmark ground truth.
 const edges=[["pelvis","chest",.39],["chest","neck",.19],["neck","head",.15],["chest","ls",.22],["chest","rs",.22],["ls","le",.29],["rs","re",.29],["le","lw",.26],["re","rw",.26],["pelvis","lh",.13],["pelvis","rh",.13],["lh","lk",.46],["rh","rk",.46],["lk","la",.43],["rk","ra",.43],["ls","rs",.40],["lh","rh",.26]];
 const neighbors=Object.fromEntries(names.map(j=>[j,edges.filter(e=>e[0]===j||e[1]===j).map(([a,b,l])=>[a===j?b:a,l])]));
 const median=a=>{if(!a.length)return null;const b=a.slice().sort((x,y)=>x-y),i=Math.floor(b.length/2);return b.length%2?b[i]:(b[i-1]+b[i])/2};
 function at(c,r,axis,v){const t=(v-c.origin[axis])/r[axis];return Number.isFinite(t)&&t>0?add(c.origin,mul(r,t)):null}
 function solve3(A,b){A=A.map((r,i)=>[...r,b[i]]);for(let i=0;i<3;i++){let p=i;for(let j=i+1;j<3;j++)if(Math.abs(A[j][i])>Math.abs(A[p][i]))p=j;[A[i],A[p]]=[A[p],A[i]];if(Math.abs(A[i][i])<1e-10)return [0,0,0];let k=A[i][i];for(let j=i;j<4;j++)A[i][j]/=k;for(let j=0;j<3;j++)if(j!==i){k=A[j][i];for(let z=i;z<4;z++)A[j][z]-=k*A[i][z]}}return A.map(r=>r[3])}
 function fit(obs,previous=null,options={}){
   const ankle=options.ankleM??.10,grounded=options.grounded===true,scale=options.scale??1,temporal=options.temporal??.035;
   if(!Number.isFinite(scale)||scale<=0||!Number.isFinite(ankle)||!Number.isFinite(temporal)||temporal<0)throw Error("Invalid fit options");
   const rays=Object.fromEntries(names.map(j=>[j,(obs[j]||[]).filter(o=>byId[o.id]&&Number.isFinite(o.u)&&Number.isFinite(o.v)).map(o=>({c:byId[o.id],r:B.ray(byId[o.id],o)}))]));
   const all=Object.values(rays).flat(),sides=new Set(all.map(x=>x.c.side));
   if(!all.length||sides.size!==1)return {joints:{},status:"unavailable"};
   const side=[...sides][0],foot=[],stereo=[];
   if(grounded)for(const j of ["la","ra"])for(const {c,r} of rays[j]){const p=at(c,r,2,ankle);if(p&&side*p[0]>.2&&side*p[0]<12)foot.push(p[0])}
   for(const j of names){const p=B.reconstruct(obs[j]||[],cams);if(p&&side*p.xyz[0]>.2&&side*p.xyz[0]<12)stereo.push(p.xyz[0])}
   // If feet are not declared grounded, do not force them to the floor.
   let depth=options.rootDepth??median(foot)??previous?.joints?.pelvis?.xyz?.[0]??median(stereo);
   if(depth===null||depth===undefined||side*depth<=0)return {joints:{},status:"unavailable"};
   const points={};for(const j of names){const ps=rays[j].flatMap(({c,r})=>{const p=at(c,r,0,depth);return p?[p]:[]});if(ps.length)points[j]=mul(ps.reduce(add,[0,0,0]),1/ps.length);else if(previous?.joints?.[j])points[j]=previous.joints[j].xyz.slice()}
   // Missing joints may be initialized from the last frame only; never invented from reference.
   for(let iter=0;iter<24;iter++){
    for(const j of (iter%2?names.slice().reverse():names)){
      const p=points[j];if(!p)continue;
      const A=[[.003,0,0],[0,.003,0],[0,0,.003]],g=[0,0,0];
      function residual(v,e,w){for(let a=0;a<3;a++){g[a]+=w*v[a]*e;for(let b=0;b<3;b++)A[a][b]+=w*v[a]*v[b]}}
      for(const {c,r} of rays[j]){const d=sub(p,c.origin),q=sub(d,mul(r,dot(d,r)));for(let a=0;a<3;a++){const v=[0,0,0].map((_,b)=>(a===b?1:0)-r[a]*r[b]);residual(v,q[a],1)}}
      for(const [k,l] of neighbors[j])if(points[k]){const d=sub(p,points[k]),n=norm(d);if(n>1e-8)residual(mul(d,1/n),n-(options.segmentLengths?.[j+':'+k]??options.segmentLengths?.[k+':'+j]??l*scale),2.4)}
      const prev=previous?.joints?.[j]?.xyz;
      if(prev)for(let a=0;a<3;a++){const v=[0,0,0];v[a]=1;residual(v,p[a]-prev[a],temporal)}
      // Optional learned relative pose and independently estimated root anchor.
      const target=options.learned?.[j]?.xyz;
      if(target)for(let a=0;a<3;a++){const v=[0,0,0];v[a]=1;residual(v,p[a]-target[a],options.learnedWeight??.12)}
      if(j==='pelvis'&&Number.isFinite(options.rootDepth))residual([1,0,0],p[0]-options.rootDepth,1.5);
      // weak shared-depth stabilizer, not a hard depth plane.
      residual([1,0,0],p[0]-depth,.025);
      if(grounded&&["la","ra"].includes(j))residual([0,0,1],p[2]-ankle,2);
      const delta=solve3(A,mul(g,-1)),n=norm(delta);points[j]=add(p,mul(delta,n>.15?.15/n:1));
    }
   }
   const result={};for(const j of names)if(points[j])result[j]={xyz:points[j],source:rays[j].length===0?"temporal-only":"anatomy-inferred",views:rays[j].length,metricValidated:false};
   return {joints:result,status:"experimental",depthAnchor:foot.length?"grounded-ankles":previous?.joints?.pelvis?"previous":"stereo-median"};
 }
 function angle(a,b,c){const u=sub(a,b),v=sub(c,b),l=norm(u)*norm(v);return l>1e-8?Math.acos(Math.max(-1,Math.min(1,dot(u,v)/l)))*180/Math.PI:null}
 function rng(seed){let s=seed>>>0;return ()=>{s=(Math.imul(s,1664525)+1013904223)>>>0;return (s+.5)/4294967296}}
 function run(){const rows=[];for(const drop of [0,.15])for(const d of [2,3,5,7,9,10]){
   const r=rng(12345+100+Math.round(drop*1000)+d),samples=[],errors=[],rootErrors=[],elbows=[],boneErrors=[],reprojection=[],directErrors=[],temporalOnlyErrors=[];let total=0,ok=0,hidden=0;
   for(const side of [-1,1])for(const y of [-3,0,3]){let prev=null;for(let i=0;i<60;i++){
    const ref=B.reference(side,d,y,i),obs=B.observe(ref,side,1,drop,r,cams);samples.push({reference:ref,observations:obs});
    const out=fit(obs,prev,{grounded:true});prev=out.status==="experimental"?out:null;const ps=out.joints;
    for(const j of names){total++;if(!ps[j])continue;ok++;const e=norm(sub(ref[j],ps[j].xyz));errors.push(e);if(ps[j].views===0){hidden++;temporalOnlyErrors.push(e)}else directErrors.push(e);for(const o of obs[j]){const q=B.project(byId[o.id],ps[j].xyz);if(q)reprojection.push(Math.hypot(q.u-o.u,q.v-o.v))}}
    if(ps.pelvis){for(const j of names)if(ps[j])rootErrors.push(norm(sub(sub(ps[j].xyz,ps.pelvis.xyz),sub(ref[j],ref.pelvis))))}
    for(const [a,b,l] of edges)if(ps[a]&&ps[b])boneErrors.push(Math.abs(norm(sub(ps[a].xyz,ps[b].xyz))-l));
    const js=["rs","re","rw"];if(js.every(j=>ps[j])){const a=angle(...js.map(j=>ps[j].xyz)),b=angle(...js.map(j=>ref[j]));if(a!==null&&b!==null)elbows.push(Math.abs(a-b))}
   }}
   rows.push({distanceM:d,dropout:drop,raw:B.evaluate(samples,cams),anatomy:{coverage:ok/total,mpjpeM:avg(errors),rootRelativeM:avg(rootErrors),elbowMaeDeg:avg(elbows),boneLengthResidualM:avg(boneErrors),meanReprojectionPx:avg(reprojection),temporalOnlyCount:hidden,observedJointMaeM:avg(directErrors),temporalOnlyMaeM:avg(temporalOnlyErrors)}});
 }return {schema:"shadow-anatomy-lab/0.1",source:"synthetic",sigmaPx:1,rows,limitations:["Same synthetic sequence and seeds as previous benchmark, not independent validation.","Soft fixed-length targets, not exact forward kinematics; generic proportions, no joint-angle limits or learned motion model yet.","Grounded ankles declared for all benchmark frames; not a contact detector.","Temporal prior uses previous frame only; no offline smoothing.","No image detector or real-motion evidence; metricValidated=false for all outputs."]}}
 return {fit,run,edges}
})(typeof module!=='undefined'?require('./human-benchmark.js'):HumanBenchmark);
if(typeof module!=='undefined'){module.exports=AnatomyLab;if(require.main===module)console.log(JSON.stringify(AnatomyLab.run(),null,2));}
