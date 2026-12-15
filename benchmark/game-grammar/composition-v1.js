'use strict';
// Compositional rule regression, NOT physical trajectories or camera training.
// Each continuation ends with the opponent's legal racket contact.
const fs=require('node:fs'),{judgeRally}=require('../../engine/rally/fip-rally');
const e=(kind,side,extra={})=>({kind,side,...extra});
const returns=[
 ['volley',h=>[e('cross_net',-h),e('racket',-h,{legalContact:true})]],
 ['direct',h=>[e('ground',-h),e('racket',-h,{legalContact:true})]],
 ['glass',h=>[e('ground',-h),e('wall',-h),e('racket',-h,{legalContact:true})]],
 ['mesh',h=>[e('ground',-h),e('fence',-h),e('racket',-h,{legalContact:true})]],
 ['double_glass',h=>[e('ground',-h),e('wall',-h),e('wall',-h),e('racket',-h,{legalContact:true})]],
 ['glass_mesh',h=>[e('ground',-h),e('wall',-h),e('fence',-h),e('racket',-h,{legalContact:true})]],
 ['mesh_glass',h=>[e('ground',-h),e('fence',-h),e('wall',-h),e('racket',-h,{legalContact:true})]],
 ['net_then_valid',h=>[e('net_ball'),e('ground',-h),e('racket',-h,{legalContact:true})]],
 ['contrapared',h=>[e('wall',h),e('ground',-h),e('racket',-h,{legalContact:true})]],
 ['backspin_return',h=>[e('ground',-h),e('cross_net',h),e('racket',-h,{legalContact:true})]],
 ['outside_rescue',h=>[e('ground',-h),e('exit',-h,{route:'side'}),e('racket',-h,{legalContact:true})]],
 ['exact_corner',h=>[e('corner',-h),e('racket',-h,{legalContact:true})]]
];
const ends=[
 ['own_ground',h=>[e('ground',h)],h=>-h],
 ['net_drop',h=>[e('net_ball'),e('ground',h)],h=>-h],
 ['direct_wall',h=>[e('wall',-h)],h=>-h],
 ['direct_fence',h=>[e('fence',-h)],h=>-h],
 ['own_fence',h=>[e('fence',h)],h=>-h],
 ['second_bounce',h=>[e('ground',-h),e('ground',-h)],h=>h],
 ['wall_then_second',h=>[e('ground',-h),e('wall',-h),e('ground',-h)],h=>h],
 ['fence_then_second',h=>[e('ground',-h),e('fence',-h),e('ground',-h)],h=>h],
 ['opponent_body',h=>[e('body_contact',-h)],h=>h],
 ['own_body',h=>[e('body_contact',h)],h=>-h],
 ['por_cuatro',h=>[e('ground',-h),e('exit',-h,{route:'end'})],h=>h],
 ['double_hit',h=>[e('racket',h,{legalContact:true})],h=>-h]
];
const counts={tests:0,matches:0,mismatch:0},errors=[];
function check(indices,endIndex,start){
 let h=start,events=[];
 for(const i of indices){events.push(...returns[i][1](h));h=-h;}
 const label=indices.map(i=>returns[i][0]).concat(ends[endIndex][0]);
 const end=ends[endIndex];events.push(...end[1](h));
 const r=judgeRally({lastHitter:start,ballId:'fixture',outsideAuthorized:true,coverageComplete:true,events:events.map((q,i)=>({...q,t:i+1,ballId:'fixture',confirmed:true}))});
 counts.tests++;
 if(r.status==='terminal'&&r.winnerSide===end[2](h))counts.matches++;
 else{counts.mismatch++;errors.push({label,start,expected:end[2](h),actual:r});}
}
for(const side of [-1,1])for(let k=0;k<ends.length;k++){
 check([],k,side);
 for(let i=0;i<returns.length;i++){
  check([i],k,side);
  for(let j=0;j<returns.length;j++)check([i,j],k,side);
 }
}
// Long loops exercise alternation and resetting the first-bounce state.
let seed=20261215;
const next=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed;};
for(let i=0;i<1000;i++){
 const n=3+next()%50,rs=Array.from({length:n},()=>next()%returns.length);
 check(rs,next()%ends.length,next()%2?1:-1);
}
const q={counts,errors,returnPatterns:returns.map(r=>r[0]),terminalPatterns:ends.map(r=>r[0]),limitations:['Constructed normalized event strings, not continuous physically realizable trajectories.','Fixed outside-play authorization for these compositions; no serve facts or observation uncertainty supplied.','Many templates share code branches, not statistically independent tests.','No camera detection or automatic score evidence.']};
fs.writeFileSync(process.argv[2]??__dirname+'/composition-result.json',JSON.stringify(q,null,2)+'\n');
console.log(JSON.stringify({counts,firstErrors:errors.slice(0,5)}));
