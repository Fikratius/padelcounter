'use strict';
// A virtual grid for checking where threads intersect the two entrance
// pupils. Independent of archived trajectories, identities and outcomes.
const {makeRig,opening}=require('./rig_sensor');
const {readScene,evaluate}=require('./rig_replay');
const fs=require('node:fs');
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
function meshGrid(){
 const {cameras,opt}=makeRig(),both=cameras.filter(c=>c.mesh);
 const rays=[];
 for(const x of [1,2,3,4,5,6]){
  for(let y=-4.5;y<=4.5;y+=.5)for(const z of [.04,.3,.75,1,1.5,2,3]){
   const pair=both.map(c=>{
    const v=[-x-c.o[0],y-c.o[1],z-c.o[2]],d=dot(c.f,v);
    if(d<=0||Math.abs(dot(c.r,v))>d*Math.tan(55*Math.PI/180)||Math.abs(v[2])>d||d>6.5)return null;
    return {c,v};
   });
   if(pair.every(Boolean))rays.push(pair);
  }
 }
 const grid=[];
 for(let y=-23;y<=23;y++){
  const row=[];
  for(let z=-23;z<=23;z++){
   const shift={meshY:y*.001,meshZ:z*.001};
   row.push(rays.filter(pair=>pair.every(({c,v})=>opening(c,v,c.o,opt,shift)>=.6)).length);
  }
  grid.push(row);
 }
 const ranks=[];
 for(let i=0;i<47;i++)for(let j=0;j<47;j++){
  const nearby=[];
  for(let a=-2;a<=2;a++)for(let b=-2;b<=2;b++)nearby.push(grid[(i+a+47)%47][(j+b+47)%47]);
  ranks.push({y:i-23,z:j-23,worst:Math.min(...nearby),center:grid[i][j],sum:nearby.reduce((s,n)=>s+n,0)});
 }
 ranks.sort((a,b)=>b.worst-a.worst||b.sum-a.sum||Math.hypot(a.y,a.z)-Math.hypot(b.y,b.z));
 return {samples:rays.length,stepMm:1,disturbanceMm:2,default:ranks.find(q=>q.y===0&&q.z===0),best:ranks[0],
  min:ranks.at(-1),grid};
}
function study(dir,people,out){
 const g=meshGrid();
 const scene=readScene(dir,people,136,270);
 const results={};
 for(const mountSide of [1,-1]){
  const mesh={phaseY:g.best.y*.001,phaseZ:g.best.z*.001};
  const cases={nominal:{},mesh,largerDeadline:{playout:.5},smallBall:{minDiameter:3},
   smallBall500:{minDiameter:3,playout:.5},allThree:{...mesh,minDiameter:3,playout:.5}};
  for(const [key,opts] of Object.entries(cases)){
   const r=evaluate(scene,{mountSide,...opts});
   const {stats:s}=r;
   results[mountSide+'/'+key]=r;
   console.log(mountSide,key,s.visible,s.stereo,s.triangulated,s.uniqueWithin25cm,s.nearNet);
  }
 }
 fs.writeFileSync(out,JSON.stringify({grid:g,results},null,2)+'\n');
}
module.exports={meshGrid};
if(require.main===module)study(...process.argv.slice(2));
