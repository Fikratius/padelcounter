'use strict';
// Geometry-based advisory model; no empirical detection probabilities.
module.exports=(function visibilityModule(){
const profile=Object.freeze({width:1280,height:800,hfov:110,vfov:90,baseline:.12,heightM:.76,yaw:25,ballDiameter:.065});
const rad=Math.PI/180,fx=640/Math.tan(55*rad),fy=400;
const cameras=[-1,1].flatMap(s=>[-1,1].map((k,i)=>({id:s+':'+i,side:s,o:[-s*.045,k*.06,.76],f:[s*Math.cos(25*rad),k*Math.sin(25*rad),0],r:[-k*Math.sin(25*rad),s*Math.cos(25*rad),0]})));
// mountSide=0 retains historical symmetric test fixtures only.
 // For an attached housing all entrance pupils are on the same side.
 // Distances are provisional modelling assumptions, not hardware measurements.
function camerasForMount(mountSide=0,gap=.015,depth=.06){
 if(![-1,0,1].includes(mountSide)||!Number.isFinite(gap)||gap<=0||gap>.10||!Number.isFinite(depth)||depth<=0||depth>.15)throw Error('invalid mount geometry');
 return cameras.map(c=>({...c,o:mountSide?[mountSide*(gap+(c.side===mountSide?depth:0)),c.o[1],c.o[2]]:c.o.slice()}));
}
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
const finite3=p=>Array.isArray(p)&&p.length>=3&&p.slice(0,3).every(Number.isFinite);
function project(c,xyz){
 const p=[xyz[1]-10,xyz[0]-5,xyz[2]],v=p.map((x,i)=>x-c.o[i]),d=dot(v,c.f),h=dot(v,c.r),z=v[2];
 if(d<=.045||Math.abs(h/d)>Math.tan(55*rad)||Math.abs(z/d)>1)return {inFrame:false,qualified:false,px:0};
 const px=profile.ballDiameter*Math.min(fx,fy)/d;
 // Ignore individual mesh-wire phase: use only robust tape obstruction.
 const t=-c.o[0]/v[0],at=c.o.map((x,i)=>x+t*v[i]);
 const tape=t>0&&t<1&&Math.abs(at[1])<=5&&at[2]>=.825&&at[2]<=.88;
 return {inFrame:true,qualified:!tape&&px>=4,px,tape,vec:v,range:Math.hypot(...v)};
}
function assess(xyz,P){
 if(!finite3(xyz))throw Error('invalid observability position');
 const p=xyz.slice(0,3),samples=[{p,w:.4}];
 for(let i=0;i<3;i++){const sigma=Math.sqrt(Math.max(0,Number.isFinite(P?.[i]?.[i])?P[i][i]:0));for(const sign of [-1,1])samples.push({p:p.map((x,j)=>x+(i===j?sign*sigma:0)),w:.1});}
 const by=Object.fromEntries(cameras.map(c=>[c.id,{inFrame:0,qualified:0}]));let any=0,stereo=0,reliableStereo=0;
 for(const {p,w} of samples){
  const pair=cameras.filter(c=>c.side===(p[1]>=10?1:-1));const qs=[];
  for(const c of pair){const q=project(c,p);by[c.id].inFrame+=w*+q.inFrame;by[c.id].qualified+=w*+q.qualified;if(q.qualified)qs.push(q);}
  any+=w*+(qs.length>0);stereo+=w*+(qs.length===2);
  if(qs.length===2){const [a,b]=qs,c=dot(a.vec,b.vec)/(a.range*b.range),angle=Math.sqrt(Math.max(0,1-c*c));const sigma=angle>0?Math.hypot(a.range,b.range)*.5/Math.min(fx,fy)/angle:Infinity;reliableStereo+=w*+(angle>=.015&&sigma<=.25);}
 }
 return {any,stereo,reliableStereo,cameras:by,weakAny:any<=.25,weakStereo:reliableStereo<.5,nearHandoff:Math.abs(p[1]-10)<.5,confirmed:false};
}
function missingPenalty(a,frame,dt){
 // Negative evidence is permitted only for an explicitly healthy,
 // searched, independently clear view. Unknown/missing camera metadata
 // is neutral; candidate rays are not certified ball measurements.
 if((frame.rayEvidence??[]).length||!Number.isFinite(dt)||dt<=0)return 0;
 let n=0;for(const [id,q] of Object.entries(a.cameras)){
  const s=frame.cameraStatus?.[id];
  if(s?.healthy===true&&s.searched===true&&s.clear===true&&q.qualified>=.8)n+=q.qualified;
 }
 return Math.min(1,6*dt*n);
}
function diverseOrder(sorted,beam){
 // Reserve distinct physical/depth families only from the already-gated
 // candidates. Never exceed the normal beam or resurrect a pruned state.
 if(!sorted.length)return [];
 const out=[],seen=new Set();for(const s of sorted){
  const key=s.mode+':'+(s.depthFamily??'unsplit');
  if(!seen.has(key)){seen.add(key);out.push(s);if(out.length>=Math.min(beam,6))break;}
 }
 for(const s of sorted)if(!out.includes(s)&&out.length<beam)out.push(s);
 return out.sort((a,b)=>b.logWeight-a.logWeight);
}
return {profile,cameras,camerasForMount,project,assess,missingPenalty,diverseOrder};
})();
