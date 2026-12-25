'use strict';

// Offline trajectory hints only. A hint is never shaped like a camera sample,
// a source pair, a tracker selection, a verified contact or a scoring event.
const vec = (p,n) => Array.isArray(p) && p.length===n && p.every(Number.isFinite);
const distance = (a,b) => Math.hypot(...a.map((x,i)=>x-b[i]));
const halfG = 9.81 / 2;

// Pivoted elimination of the six normal equations. Times are centred and
// scaled to keep position and velocity columns comparable for short arcs.
function solve(matrix) {
  for (let i=0;i<6;i++) {
    let k=i;
    for (let j=i+1;j<6;j++) if (Math.abs(matrix[j][i])>Math.abs(matrix[k][i])) k=j;
    [matrix[i],matrix[k]]=[matrix[k],matrix[i]];
    const pivot=matrix[i][i];
    if (!Number.isFinite(pivot) || Math.abs(pivot)<1e-7) return null;
    for (let c=i;c<=6;c++) matrix[i][c]/=pivot;
    for (let r=0;r<6;r++) if (r!==i) {
      const factor=matrix[r][i];
      for (let c=i;c<=6;c++) matrix[r][c]-=factor*matrix[i][c];
    }
  }
  return matrix.map(row=>row[6]);
}

function positionAt(flight,t) {
  const dt=t-flight.center;
  return flight.origin.map((x,i)=>x+flight.velocity[i]*dt-(i===2?halfG*dt*dt:0));
}

// Minimise squared perpendicular distance to each original ray at its own
// shutter time. Apply (I - uu^T) to remove the unknown distance along u.
function fitFlight(samples,cameras,center,scale) {
  const matrix=Array.from({length:6},()=>Array(7).fill(0));
  for (const {camera,pixel,t} of samples) {
    const cam=cameras[camera], raw=cam.ray(pixel);
    if (!vec(raw,3) || !vec(cam.C,3) || Math.hypot(...raw)<1e-9) return null;
    const norm=Math.hypot(...raw);
    const u=raw.map(x=>x/norm);
    const dt=t-center, target=[cam.C[0],cam.C[1],cam.C[2]+halfG*dt*dt];
    for (let i=0;i<3;i++) {
      const row=u.map((x,j)=>Number(i===j)-u[i]*x);
      const a=[...row,...row.map(x=>x*dt/scale)];
      const b=row.reduce((s,x,j)=>s+x*target[j],0);
      for (let j=0;j<6;j++) {
        for (let k=0;k<6;k++) matrix[j][k]+=a[j]*a[k];
        matrix[j][6]+=a[j]*b;
      }
    }
  }
  const coef=solve(matrix);
  if (!vec(coef,6)) return null;
  return {center,origin:coef.slice(0,3),velocity:coef.slice(3).map(v=>v/scale)};
}

function sameTrack(a,b) {
  return a.batch===b.batch && a.trackA===b.trackA && a.trackB===b.trackB;
}

// PadelVic replay uses Panasonic's 50 Hz frame lattice. Extraction restarts
// track numbering every batch. Reject reused frames, association switches,
// unknown timing and any other model's estimates, including previous hints.
function isPair(p) {
  return p?.source==='two_source_rays' && p.ambiguous!==true &&
    Number.isInteger(p.batch) && typeof p.trackA==='string' && p.trackA.length>0 &&
    typeof p.trackB==='string' && p.trackB.length>0 &&
    Number.isInteger(p.frame) && p.frame>=0 && Number.isInteger(p.frameB) && p.frameB>=0 &&
    Number.isFinite(p.t) && Number.isFinite(p.dt) && Math.abs(p.dt)<=.010 &&
    Number.isFinite(p.readyAt) && p.readyAt>=Math.max(p.t,p.t+p.dt) &&
    vec(p.a,2) && vec(p.b,2);
}

// Use at most 100 ms of measured support on either side. Support may itself
// contain a single missed tick, but it can never include a model prediction.
function flank(pairs,index,direction) {
  const out=[pairs[index]];
  for (let i=index+direction;pairs[i];i+=direction) {
    const p=pairs[i];
    if (!sameTrack(out[0],p) || Math.abs(p.frame-out[0].frame)>5 ||
        Math.abs(p.frame-out.at(-1).frame)>2) break;
    out.push(p);
  }
  return direction<0 ? out.reverse() : out;
}

function bridgeGap(left,right,cameras) {
  const reject=reason=>({reason,scoreEligible:false});
  if (left.length<2 || right.length<2 || left.length+right.length<5) return reject('support');
  const pairs=left.concat(right);
  if (!pairs.every(isPair)) return reject('invalid_pair');
  const a=left.at(-1), b=right[0], gap=b.frame-a.frame-1;
  if (gap<1 || gap>3 || a.frame-left[0].frame>5 || right.at(-1).frame-b.frame>5)
    return reject('span');
  if (!pairs.every(p=>sameTrack(a,p))) return reject('association');
  for (let i=1;i<pairs.length;i++) {
    const p=pairs[i], q=pairs[i-1], steps=p.frame-q.frame;
    if (steps<=0 || (p!==b && steps>2) || p.frameB<=q.frameB ||
        Math.abs(p.t-q.t-steps/50)>1e-6 || p.t+p.dt<=q.t+q.dt) return reject('clock');
  }
  const samples=pairs.flatMap(p=>[
    {camera:0,pixel:p.a,t:p.t},
    {camera:1,pixel:p.b,t:p.t+p.dt}
  ]);
  const center=(a.t+b.t)/2;
  const flight=fitFlight(samples,cameras,center,pairs.at(-1).t-pairs[0].t);
  if (!flight) return reject('geometry');
  const speed=Math.hypot(...flight.velocity);
  if (speed<1.2 || speed>42) return reject('speed');
  const errors=[];
  for (const s of samples) {
    const xyz=positionAt(flight,s.t);
    const [x,y,z]=xyz;
    if (x<.1 || x>9.9 || y<.1 || y>19.9 || z<.12 || z>7) return reject('surface');
    const uv=cameras[s.camera].project(xyz);
    if (!vec(uv,2)) return reject('projection');
    errors.push(distance(uv,s.pixel));
  }
  const rms=Math.sqrt(errors.reduce((sum,x)=>sum+x*x,0)/errors.length);
  if (Math.max(...errors)>5 || rms>2.5) return reject('reprojection');
  // Never bridge a possible strike on the net. Horizontal motion is linear
  // and height is concave, so its minimum on this interval is at an end.
  const [start,end]=[a.t,b.t].map(t=>positionAt(flight,t));
  if (Math.min(start[1],end[1])<=10.2 && Math.max(start[1],end[1])>=9.8 &&
      Math.min(start[2],end[2])<1.2) return reject('net');
  const readyAt=Math.max(...pairs.map(p=>p.readyAt));
  const estimates=Array.from({length:gap},(_,i)=>{
    const frame=a.frame+i+1, t=a.t+(i+1)/50;
    return {frame,t,position:positionAt(flight,t),readyAt,observed:false,scoreEligible:false,
      batch:a.batch,trackA:a.trackA,trackB:a.trackB};
  });
  const imageModels=cameras.map(({project},i)=>{
    const field=i?'b':'a', from=a.t+(i?a.dt:0), to=b.t+(i?b.dt:0);
    const error=(pair,t)=>project(positionAt(flight,t)).map((v,j)=>pair[field][j]-v);
    return {from,to,startError:error(a,from),endError:error(b,to)};
  });
  return {reason:'flight_estimate',flight,estimates,imageModels,observed:false,scoreEligible:false,
    support:pairs.map(p=>[p.frame,p.frameB]),rms};
}

// A moving ball does not follow a straight image chord. Keep the 3-D arc's
// projected curvature but anchor the image correction at each actual shutter
// time. This cancels local camera offsets. These two search centres are not
// observations and must not be triangulated as independent measurements.
function searchCenter(bridge,cameras,camera,t) {
  const model=bridge.imageModels[camera];
  if (!Number.isFinite(t) || t<=model.from || t>=model.to) return null;
  const fraction=(t-model.from)/(model.to-model.from);
  const p=cameras[camera].project(positionAt(bridge.flight,t));
  const pixel=p.map((v,i)=>v+(1-fraction)*model.startError[i]+fraction*model.endError[i]);
  return {pixel,readyAt:bridge.estimates[0].readyAt,observed:false,scoreEligible:false};
}

function recoverGaps(pairs,cameras) {
  const bridges=[],rejections={};
  for (let i=1;i<pairs.length;i++) {
    const steps=pairs[i].frame-pairs[i-1].frame;
    if (steps<=0) throw Error('unordered source pairs');
    if (steps<2 || steps>4) continue;
    const result=bridgeGap(flank(pairs,i-1,-1),flank(pairs,i,1),cameras);
    if (result.estimates) bridges.push(result);
    else rejections[result.reason]=(rejections[result.reason]||0)+1;
  }
  return {bridges,rejections,scoreEligible:false};
}

module.exports={recoverGaps,bridgeGap,positionAt,searchCenter,sameTrack};
