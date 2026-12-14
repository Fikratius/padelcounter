'use strict';
// Parametric geometry lab; no claims about real lens performance.
// Coordinate convention raw: length, width, height; canonical: width,length,height.
const fs=require('node:fs');
const {fixture}=require('./ideal_trajectory_lab');
const {triangulate}=require('../../engine/vision/tracker');
const rad=Math.PI/180,R=.0325;
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),sub=(a,b)=>a.map((x,i)=>x-b[i]),norm=a=>Math.hypot(...a),unit=a=>a.map(x=>x/norm(a));
const add=(a,b)=>a.map((x,i)=>x+b[i]),mul=(a,k)=>a.map(x=>x*k);
const cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const base={baseline:.12,face:-.045,height:.76,yaw:25,pitch:0,hfov:110,vfov:90,width:1280,heightPx:800,minPx:4,minFraction:.6};
function cameras(cfg){
 return [-1,1].flatMap(s=>[-1,1].map((k,i)=>{
  const y=cfg.yaw*rad,p=cfg.pitch*rad;
  const f=[s*Math.cos(y)*Math.cos(p),k*Math.sin(y)*Math.cos(p),Math.sin(p)];
  const r=[-k*Math.sin(y),s*Math.cos(y),0],u=cross(f,r);
  return {id:s+':'+i,side:s,o:[cfg.mountSide?cfg.mountSide*(cfg.mountGap+(s===cfg.mountSide?cfg.mountDepth:0)):s*cfg.face,k*cfg.baseline/2,cfg.height],f,r,u};
 }));
}
function mesh(o,p,cfg){
 const d=p[0]-o[0],t=-o[0]/d;if(!Number.isFinite(t)||t<=0||t>=1)return false;
 const q=add(o,mul(sub(p,o),t)),y=q[1],z=q[2];
 if(Math.abs(y)>5||z<0||z>.88)return false;
 const pitch=cfg.meshPitch??.047,wire=cfg.meshWire??.0032,py=y-(cfg.meshPhaseY??0),pz=z-(cfg.meshPhaseZ??0);
 return z>=.825||Math.abs(py/pitch-Math.round(py/pitch))*pitch<wire*.5||Math.abs(pz/pitch-Math.round(pz/pitch))*pitch<wire*.5;
}
function body(o,p,people){
 const D=sub(p,o),a=D[0]**2+D[1]**2;if(a<1e-6)return false;
 for(const h of people){
  const x=o[0]-(h.xy[1]-10),y=o[1]-(h.xy[0]-5),b=2*(x*D[0]+y*D[1]),q=x*x+y*y-.25**2,disc=b*b-4*a*q;
  if(disc<0)continue;
  const lo=Math.max(.006,(-b-Math.sqrt(disc))/(2*a)),hi=Math.min(.99,(-b+Math.sqrt(disc))/(2*a));
  if(lo>hi)continue;
  const zl=o[2]+D[2]*lo,zh=o[2]+D[2]*hi;
  if(Math.min(zl,zh)<=1.75&&Math.max(zl,zh)>=0)return true;
 }
 return false;
}
function project(c,p,people,cfg){
 const d=sub(p,c.o),depth=dot(d,c.f),tx=Math.tan(cfg.hfov*rad/2),ty=Math.tan(cfg.vfov*rad/2);
 if(depth<=.045)return null;
 const x=dot(d,c.r)/depth,y=dot(d,c.u)/depth;
 if(Math.abs(x)>=tx||Math.abs(y)>=ty)return null;
 const px=R*cfg.width/(depth*tx);
 if(px<cfg.minPx)return null;
 const samples=[p,add(p,mul(c.r,R*.69)),add(p,mul(c.r,-R*.69)),add(p,mul(c.u,R*.69)),add(p,mul(c.u,-R*.69))];
 const fraction=samples.filter(q=>!mesh(c.o,q,cfg)&&!body(c.o,q,people)).length/5;
 if(fraction<cfg.minFraction)return null;
 const U=Math.round((.5+x/(2*tx))*cfg.width*8)/8,V=Math.round((.5-y/(2*ty))*cfg.heightPx*8)/8;
 if(U<0||U>=cfg.width||V<0||V>=cfg.heightPx)return null;
 const ray=unit(add(c.f,add(mul(c.r,(U/cfg.width-.5)*2*tx),mul(c.u,(.5-V/cfg.heightPx)*2*ty))));
 // Match legacy 0.5mrad at baseline; reduced projected size does not
 // make the bearing more precise. Higher resolution reduces quantization.
 const sigma=.0005*(1280/cfg.width)*(tx/Math.tan(55*rad))*Math.max(1,4/px);
 return {camera:c.id,side:c.side,origin:c.o,direction:ray,angularSigma:sigma,px,fraction,provenance:'input_ray'};
}
function rays(cs,p,people,cfg){
 const q=[p[1]-10,p[0]-5,p[2]];
 return cs.filter(c=>c.side===Math.sign(q[0])).map(c=>project(c,q,people,cfg)).filter(Boolean);
}
function stereo(rs){
 if(rs.length!==2)return null;const q=triangulate(rs);return q?{xyz:[q.position[1]+5,q.position[0]+10,q.position[2]],sigma:q.sigma}:null;
}
function suite(offsets=[0,-1.7,1.7]){
 return offsets.flatMap(x=>['net','wall','double','contra'].map(k=>fixture(k,x)));
}
function measure(cfg,fixtures=suite(),fps=50){
 const cs=cameras(cfg),counts={frames:0,any:0,stereo:0,accurateStereo:0,nearFrames:0,nearAny:0,nearStereo:0,contactFrames:0,contactAny:0,contactStereo:0,blindMax:0,stereoGapMax:0,byKind:{}};
 for(const f of fixtures){
  let b=0,g=0;
  for(let i=0;i<=Math.round(f.duration*fps);i++){
   const t=i/fps,p=f.xyz(t),rs=rays(cs,p,f.people(t).players,cfg),q=stereo(rs),ok=!!q&&norm(sub(q.xyz,p))<=.25;
   counts.frames++;counts.any+=+!!rs.length;counts.stereo+=+!!q;counts.accurateStereo+=+ok;
   b=rs.length?0:b+1;g=q?0:g+1;counts.blindMax=Math.max(counts.blindMax,b/fps);counts.stereoGapMax=Math.max(counts.stereoGapMax,g/fps);
   if(Math.abs(p[1]-10)<1){counts.nearFrames++;counts.nearAny+=+!!rs.length;counts.nearStereo+=+ok;}
   const e=f.knots.find(k=>Math.abs(k.t-t)<=.06+1e-9);
   if(e){counts.contactFrames++;counts.contactAny+=+!!rs.length;counts.contactStereo+=+ok;
    const c=counts.byKind[e.kind]??={frames:0,any:0,stereo:0};c.frames++;c.any+=+!!rs.length;c.stereo+=+ok;
   }
  }
 }
 // Score weights favor visibility around contacts, not just average coverage.
 const score=.40*counts.contactStereo/counts.contactFrames+.25*counts.contactAny/counts.contactFrames+.20*counts.accurateStereo/counts.frames+.15*counts.nearAny/counts.nearFrames;
 return {cfg,counts,score};
}
function main(out){
 const baseline=measure(base),cases=[];
 for(const face of [-.045,.045])for(const baseline of [.12,.18,.24])for(const yaw of [0,10,20,25,35])for(const pitch of [-12,0,12])for(const hfov of [90,110,130,150])for(const minPx of [4,3,2]){
  const cfg={...base,face,baseline,yaw,pitch,hfov,minPx};
  cases.push(measure(cfg));
 }
 cases.sort((a,b)=>b.score-a.score);
 const fixed=cases.filter(q=>q.cfg.baseline===.12&&q.cfg.hfov===110&&q.cfg.minPx===4).slice(0,5);
 const nominal=cases.filter(q=>q.cfg.hfov===110&&q.cfg.minPx===4).slice(0,5);
 const relaxed=cases.filter(q=>q.cfg.hfov===110&&q.cfg.minPx===3).slice(0,5);
 const oneFactors=[{face:.045},{yaw:10},{baseline:.18},{baseline:.24},{pitch:-12},{hfov:130},{minPx:3},{minPx:2}].map(x=>measure({...base,...x}));
 const outData={baseline,cases:cases.length,top:cases.slice(0,15),fixed,nominal,relaxed,oneFactors,scoreEligible:false,limitations:['Pin-hole approximation, not calibrated wide-angle M12 optics.','Face +45mm is a proposed mounting variant, not a measured physical camera relocation.','Lower pixel thresholds assume successful detection and are not demonstrated.','Stationary synthetic player masks and no housing obstruction, real blur or noise.','Development suite reused for selection.']};
 fs.writeFileSync(out,JSON.stringify(outData,null,2));
 for(const [k,q] of [['baseline',baseline],['fixed',fixed[0]],['nominal',nominal[0]],['relaxed',relaxed[0]],['top',cases[0]],...oneFactors.map((q,i)=>['one'+i,q])])console.log(k,JSON.stringify(q));
}
if(require.main===module)main(process.argv[2]);
module.exports={base,cameras,rays,stereo,measure,suite};
