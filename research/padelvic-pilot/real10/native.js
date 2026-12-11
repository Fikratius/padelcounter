/* Native Panasonic/GoPro diagnostic, no re-projection into the net cameras.
   Each input point is a pinned pair of 2D detections on the captured frames. */
function nativeRebuild10(track, calibration) {
  function ray(o,uv) {
    const [u,v]=uv, [k1,k2]=o.D;
    const a=(u-o.K[0][2])/o.K[0][0],b=(v-o.K[1][2])/o.K[1][1];
    let x=a,y=b;
    for(let i=0;i<9;i++){
      const r=x*x+y*y, f=1+k1*r+k2*r*r;
      if(f<.25)return null;
      x=a/f;y=b/f;
    }
    const p=[0,1,2].map(j=>o.R[0][j]*x+o.R[1][j]*y+o.R[2][j]);
    return unit(V(p[1],p[0],p[2]));
  }
  const C=calibration.map(o=>V(o.C[1]-10,o.C[0]-5,o.C[2]));
  const rows=[];
  for(const f of track){
    const U=ray(calibration[0],f.a),Vv=ray(calibration[1],f.b);
    if(!U||!Vv)continue;
    const D=dot(U,Vv), den=1-D*D;
    if(den<Math.sin(1.7*RAD)**2)continue;
    const w=sub(C[0],C[1]),d=dot(U,w),e=dot(Vv,w);
    const k=(D*e-d)/den,l=(e-D*d)/den;
    if(k<4||k>40||l<4||l>40)continue;
    const a=add(C[0],mul(U,k)),b=add(C[1],mul(Vv,l)),delta=sub(a,b);
    const p=mul(add(a,b),.5),sep=Math.hypot(delta.x,delta.y,delta.z);
    if(sep>.17||Math.abs(p.x)>10.28||Math.abs(p.y)>5.35||p.z<-.16||p.z>7)continue;
    rows.push({t:f.t,p,sep,angle:Math.acos(clamp(D,-1,1))/RAD,support:2});
  }
  return rows;
}

function nativeGlass10(r,e,turnPoints,events,gapLimit) {
  // Native elevated cameras see both halves; this rule must see an airborne,
  // continuous cross-court path, not assume a camera corresponds to a half.
  let j=e.before;
  while(j>0&&e.t-r[j-1].t<1.65&&r[j].t-r[j-1].t<=gapLimit&&
    e.side*(r[j].p.x-r[j-1].p.x)>-.16&&r[j-1].p.z>.19)j--;
  const ahead=r[j], crossed=e.side*ahead.p.x<-.5;
  const noInterveningTurn=!turnPoints.some(u=>u.t>ahead.t+.05&&u.t<e.t-.07&&
    !events.some(v=>Math.abs(v.t-u.t)<.12));
  return crossed&&noInterveningTurn?{kind:'opponent-glass',label:'Непрерывный перелёт с другой стороны до стекла'}:{kind:'unknown',label:'Стекло: по записи не подтверждён перелёт от соперника'};
}

function nativeNet10(r) {
  // Both elevated source cameras capture the approach and the drop. Keep
  // conservative margins because calibration and camera sync are approximate.
  const decisions=[];
  for(let i=2;i<r.length-2;i++){
    const c=r[i],s=Math.sign(c.p.x),ab=Math.abs(c.p.x);
    if(ab<.45||ab>1.5||Math.abs(c.p.y)>4.4||c.sep>.11)continue;
    const pre=r.slice(0,i).filter(o=>c.t-o.t>=.055&&c.t-o.t<=.20).at(0);
    if(!pre||Math.sign(pre.p.x)!==s||pre.sep>.11)continue;
    const dx=(c.p.x-pre.p.x)/(c.t-pre.t),dt=(s*R-c.p.x)/dx;
    if(-s*dx<5||-s*dx>30||dt<.025||dt>.15)continue;
    const hit=c.t+dt, slopeZ=(c.p.z-pre.p.z)/(c.t-pre.t);
    const projZ=c.p.z+slopeZ*dt-.5*G*dt*dt;
    if(projZ<.30||projZ>TAPE+R-.045)continue;
    const after=r.slice(i+1).filter(o=>o.t>=hit-.035&&o.t<=hit+.19);
    if(after.length<3||after.some(o=>o.p.x*s<.10||Math.abs(o.p.x)>.72||o.sep>.075))continue;
    const start=after[0], later=after.at(-1),d=later.t-start.t;
    if(d<.067||later.t<hit+.075||later.p.z>.69||later.p.z<.15||start.p.z-later.p.z<.17)continue;
    if(Math.max(...after.map(o=>o.p.y))-Math.min(...after.map(o=>o.p.y))>.36)continue;
    if(!rallyPhaseBefore9(r,pre.t))continue;
    decisions.push({kind:'net',winnerSide:-s,t:hit,readyAt:later.t,
      reason:'В двух исходных ракурсах: мяч подошёл к сетке и резко опустился на стороне ударившего',
      method:'Panasonic + GoPro, без камерной модели под лентой'});
  }
  return {decision:decisions.sort((a,b)=>a.readyAt-b.readyAt)[0]??null,phaseBlocked:false};
}
