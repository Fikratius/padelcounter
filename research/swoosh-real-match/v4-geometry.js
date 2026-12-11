
const modelCenter={x:__NEAR_SIGN__*25.5,y:0,z:7.6};
const modelVolume={x:[-10,10],y:[-5,5],z:[.033,6],samples:13};
const floorRayCM=__RAYS_CM__;
function rayBall(intercept,h){
 const F=1-h/modelCenter.z;
 return V(intercept[0]*.01*F+modelCenter.x*(1-F),intercept[1]*.01*F+modelCenter.y*(1-F),h);
}
function plausibleWindow(ray){
 if(!ray)return null;
 let [lo,hi]=modelVolume.z;
 for(const [a,b,lim] of [[ray[0]*.01,modelCenter.x,modelVolume.x],[ray[1]*.01,modelCenter.y,modelVolume.y]]){
  const slope=(b-a)/modelCenter.z;
  if(Math.abs(slope)<1e-8){if(a<lim[0]||a>lim[1])return null;continue;}
  const t1=(lim[0]-a)/slope,t2=(lim[1]-a)/slope;
  lo=Math.max(lo,Math.min(t1,t2));hi=Math.min(hi,Math.max(t1,t2));
 }
 return lo<=hi?[lo,hi]:null;
}
function geometryRealPeople(data,idx){
 const row=data.frames[idx];
 if(!row)return [];
 const found=[];
 for(let i=0;i<data.ids.length;i++){
  const x=row[2*i],y=row[2*i+1];
  if(!Number.isFinite(x)||!Number.isFinite(y))continue;
  found.push({x:x*.01,y:y*.01,z:0,r:.25,h:1.75,tag:"T"+data.ids[i],team:i%2,tint:["#73dbea","#ffaf91","#b4c6ff","#d8f859"][i%4]});
 }
 return found;
}
function scanGeometry(data,mount){
 const cs=makeCameras(mount),N=modelVolume.samples;
 const counts=cs.map(c=>({id:c.id,all:0,some:0,none:0}));counts.push({id:"Хотя бы одна",all:0,some:0,none:0});
 let sourceLabeled=0,usable=0,noRay=0,outsideModel=0,missingPlayerFrames=0;
 const ballIdx=data.ids.length*2;
 for(let f=0;f<data.frames.length;f++){
  if(!Number.isFinite(data.frames[f][ballIdx])||!Number.isFinite(data.frames[f][ballIdx+1]))continue;
  sourceLabeled++;
  const ray=floorRayCM[f];
  if(!ray){noRay++;continue;}
  const span=plausibleWindow(ray);
  if(!span){outsideModel++;continue;}
  const people=geometryRealPeople(data,f);
  if(people.length!==4){missingPlayerFrames++;continue;}
  usable++;
  const seen=[0,0,0,0,0];
  for(let n=0;n<N;n++){
   const h=lerp(span[0],span[1],n/(N-1)),p=rayBall(ray,h);
   let v=false;
   for(let c=0;c<cs.length;c++)if(observe(cs[c],p,people).ok){seen[c]++;v=true;}
   if(v)seen[4]++;
  }
  for(let j=0;j<seen.length;j++){
    if(seen[j]===N)counts[j].all++;
    if(seen[j]>0)counts[j].some++;
    else counts[j].none++;
  }
 }
 return {method:"For each eligible source frame, sample 13 heights along the single-camera ray in the assumed 20x10 m and 0.033–6 m volume. Screen, mesh and player model only. These are sample bounds, not measurements.",mount,sourceFrames:data.frames.length,sourceLabeled,usable,withoutBallLabel:data.frames.length-sourceLabeled,noRay,outsideModel,missingPlayerFrames,heightSamples:N,counts};
}
