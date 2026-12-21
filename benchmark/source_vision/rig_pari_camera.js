'use strict';
const {C,R,f,c,k1,k2}=require('./rig_pari_calibration.json');
function ray([x,y]) {
 const u=(x-c[0])/f,v=(y-c[1])/f;
 let s=1;
 for(let i=0;i<12;i++){
  const r2=(u*u+v*v)*s*s;
  s=1/(1+k1*r2+k2*r2*r2);
 }
 return R[2].map((t,j)=>t+s*(u*R[0][j]+v*R[1][j]));
}
function floor(pixels,z=0){
 const d=ray(pixels);
 return C.slice(0,2).map((w,j)=>w+(z-C[2])*d[j]/d[2]);
}
function project(p){
 const [x,y,z]=R.map(row=>row.reduce((s,v,j)=>s+v*(p[j]-C[j]),0));
 const r2=(x*x+y*y)/(z*z);
 return [x,y].map((v,j)=>c[j]+v*f*(1+k1*r2+k2*r2*r2)/z);
}
module.exports={C,ray,floor,project};
