'use strict';
// Candidate calibration only. Never certifies scoring.
function cameraAdapter(cal,{pixelScale=1,reverseCourt=false}={}){
 const {C,R,f,c,k1=0,k2=0}=cal;
 if(!Number.isFinite(pixelScale)||pixelScale<=0||!Number.isFinite(f)||f<=0||C.length!==3||R.length!==3||R.some(row=>row.length!==3)||c.length!==2||![...C,...R.flat(),...c,k1,k2].every(Number.isFinite)) throw Error('invalid calibration');
 // Rotate 180 degrees about court centre to preserve handedness.
 const world=p=>reverseCourt?[10-p[0],20-p[1],p[2]]:p.slice();
 const direction=d=>reverseCourt?[-d[0],-d[1],d[2]]:d;
 function ray([x,y]){
  const u=(x/pixelScale-c[0])/f,v=(y/pixelScale-c[1])/f;
  let s=1;
  for(let i=0;i<12;i++){const r2=(u*u+v*v)*s*s;s=1/(1+k1*r2+k2*r2*r2);}
  return direction(R[2].map((t,j)=>t+s*(u*R[0][j]+v*R[1][j])));
 }
 const center=world(C);
 function floor(p,z=0){const d=ray(p);if(Math.abs(d[2])<1e-9)throw Error('parallel ray');return center.slice(0,2).map((w,j)=>w+(z-center[2])*d[j]/d[2]);}
 function project(p){const q=world(p);const [x,y,z]=R.map(row=>row.reduce((s,v,j)=>s+v*(q[j]-C[j]),0));if(z<=0)throw Error('behind camera');const r2=(x*x+y*y)/(z*z);return [x,y].map((v,j)=>pixelScale*(c[j]+v*f*(1+k1*r2+k2*r2*r2)/z));}
 return {C:center,ray,floor,project,calibrationCertified:cal.calibration_certified===true};
}
module.exports={cameraAdapter};
