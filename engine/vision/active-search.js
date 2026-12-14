'use strict';
// Bounded covariance-aware pixel proposals; not observations or scoring evidence.
module.exports=(function activeModule(){
 const {cameras,profile,project}=require('./observability');
 const norm=a=>Math.hypot(...a),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),lerp=(a,b,w)=>a+(b-a)*w;
 function fixedCamera(cam,cal){
  if(cal.width!==profile.width||cal.height!==profile.height||cal.hfov!==profile.hfov||cal.vfov!==profile.vfov)return null;
  return cameras.find(c=>c.side===cam.side&&['origin','forward','right'].every((k,i)=>norm(cam[k].map((x,j)=>x-[c.o,c.f,c.r][i][j]))<1e-6))??null;
 }
 function ellipse(cam,xyz,cov){
  if(!Array.isArray(cov)||cov.length!==3||cov.some(r=>!Array.isArray(r)||r.length!==3||!r.every(Number.isFinite)))return null;
  const p=cam.projectXYZ(xyz);if(!p)return null;
  const J=[[],[]],eps=.001;
  for(let j=0;j<3;j++){const q=cam.projectXYZ(xyz.map((v,i)=>v+(i===j?eps:0)));if(!q)return null;for(let i=0;i<2;i++)J[i][j]=(q[i]-p[i])/eps;}
  const m=J.map(a=>J.map(b=>a.reduce((s,x,i)=>s+x*dot(cov[i],b),0)));
  const a=m[0][0]+2.25,b=(m[0][1]+m[1][0])/2,c=m[1][1]+2.25;
  const sigma=Math.sqrt(Math.max(0,(a+c+Math.hypot(a-c,2*b))/2));
  if(!(a>0&&c-b*b/a>0&&sigma<=28))return null;
  return {p,sigma,L:[Math.sqrt(a),b/Math.sqrt(a),Math.sqrt(c-b*b/a)]};
 }
 function plan(cam,cal,forecast,impact,batch,{budget=384}={}){
  if(!Number.isInteger(budget)||budget<1||budget>768)throw Error('invalid active search budget');
  const fixed=fixedCamera(cam,cal);if(!fixed)return {reason:'geometry_mismatch',proposals:[],frames:[]};
  const fs=batch.frames,t0=fs[0]?.t,t1=fs.at(-1)?.t,span=t1-t0;
  if(!(span>0))return {reason:'short_window',proposals:[],frames:[]};
  const groups=new Map();
  for(const h of [...forecast,...impact]){
   const ps=h.points??fs.map(f=>{const w=(f.t-t0)/span;return h.start.map((v,j)=>lerp(v,h.end[j],w)+(j===2?4.905*(f.t-t0)*(t1-f.t):0));});
   if(ps.length!==fs.length||!h.startCov||!h.endCov)continue;
   const projected=ps.map((p,i)=>{
    const g=project(fixed,p);
    if(Math.sign(p[1]-10)!==cam.side||!g.inFrame||g.tape||g.px<1.5)return null;
    const w=(fs[i].t-t0)/span,cov=h.startCov.map((r,j)=>r.map((v,k)=>lerp(v,h.endCov[j][k],w)));
    const e=ellipse(cam,p,cov);if(!e)return null;
    const [x,y]=e.p.map((v,j)=>v-batch.roi[j]),f=fs[i];
    if(x<4||y<4||x>=f.width-4||y>=f.height-4)return null;
    return {...e,p:[x,y],px:g.px};
   });
   for(let i=0;i<projected.length;){
    if(!projected[i]){i++;continue;}let j=i+1;while(j<projected.length&&projected[j])j++;
    if(j-i>=3){const key=i+':'+j,list=groups.get(key)??[];list.push({h,pp:projected.slice(i,j),i,j});groups.set(key,list);}
    i=j;
   }
  }
  const selected=[...groups.values()].sort((a,b)=>(b[0].j-b[0].i)-(a[0].j-a[0].i)||Math.max(...b.map(x=>x.h.weight??0))-Math.max(...a.map(x=>x.h.weight??0)))[0];
  if(!selected)return {reason:'no_visible_bounded_path',proposals:[],frames:[]};
  const {i,j}=selected[0],local=fs.slice(i,j),offsets=[];
  for(const a of [-2,-1,0,1,2])for(const b of [-2,-1,0,1,2])for(const da of [-.75,0,.75])for(const db of [-.75,0,.75]){
   if(Math.hypot(a,b)>2.5||Math.hypot(a+da,b+db)>2.5)continue;
   offsets.push({a,b,da,db,cost:a*a+b*b+da*da+db*db});
  }
  offsets.sort((a,b)=>a.cost-b.cost);
  const proposals=[],seen=new Set(),families=selected.sort((a,b)=>(b.h.weight??0)-(a.h.weight??0)).slice(0,12);
  outer:for(const off of offsets)for(const {h,pp} of families){
   const points=pp.map((e,k)=>{const w=k/(pp.length-1),a=off.a+w*off.da,b=off.b+w*off.db;return [e.p[0]+e.L[0]*a,e.p[1]+e.L[1]*a+e.L[2]*b];});
   if(points.some(([x,y],k)=>x<4||y<4||x>=local[k].width-4||y>=local[k].height-4))continue;
   const key=points.flat().map(x=>Math.round(x*2)).join('/');
   if(seen.has(key))continue;seen.add(key);proposals.push({points,mode:h.mode??'flight',source:'observability_active',confirmed:false});
   if(proposals.length>=budget)break outer;
  }
  return {reason:'planned',proposals,frames:local,partial:i!==0||j!==fs.length,handoff:forecast.some(h=>Math.sign(h.start[1]-10)!==Math.sign(h.end[1]-10)),subFour:families.some(f=>f.pp.some(p=>p.px<4)),maxSigma:Math.max(...families.flatMap(f=>f.pp.map(p=>p.sigma))),families:families.length};
 }
 return {fixedCamera,ellipse,plan};
})();
