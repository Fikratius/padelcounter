'use strict';
// Conditional clearance audit. Bounds assume a maximum player speed and
// position error; they are not measured visibility or referee evidence.
function clearanceEnvelope(camera,ball,t,samples,{maxAge=.25,maxSpeed=8,positionError=.15,bodyRadius=.35,ballRadius=.0325}={}){
 const disks=[];
 for(let id=0;id<4;id++){
  const usable=samples.filter(s=>s.source==='detected'&&Number.isFinite(s.t)&&Math.abs(s.t-t)<=maxAge+1e-9&&Array.isArray(s.players?.[id])&&s.players[id].length===2&&s.players[id].every(Number.isFinite));
  if(!usable.length)return {status:'unknown',reason:'missing_player',player:id};
  usable.sort((a,b)=>Math.abs(a.t-t)-Math.abs(b.t-t));
  const s=usable[0],age=Math.abs(s.t-t);
  disks.push({center:s.players[id],radius:bodyRadius+positionError+maxSpeed*age+ballRadius,age});
 }
 const dx=ball.x-camera.x,dy=ball.y-camera.y,d2=dx*dx+dy*dy;
 if(!Number.isFinite(d2)||d2<1e-9)return {status:'unknown',reason:'invalid_ray'};
 const margins=disks.map(d=>{const [x,y]=d.center,k=Math.max(0,Math.min(1,((x-camera.x)*dx+(y-camera.y)*dy)/d2));return Math.hypot(x-camera.x-k*dx,y-camera.y-k*dy)-d.radius;});
 return {status:margins.every(m=>m>0)?'conditionally_clear':'unknown',reason:margins.every(m=>m>0)?'bounded_disks_clear':'possible_occlusion',minMargin:Math.min(...margins),maxAge:Math.max(...disks.map(d=>d.age)),confirmed:false};
}
module.exports={clearanceEnvelope};
