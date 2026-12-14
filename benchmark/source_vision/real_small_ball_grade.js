'use strict';
const fs=require('node:fs'),{detect,response,kernel}=require('./small_ball_temporal');
const {frames,proposals,noise}=JSON.parse(fs.readFileSync(0,'utf8'));
const last=frames.at(-1),dt=last.t-frames[0].t,k=kernel(),opts={noise,threshold:5,margin:.5};
const sequence=detect(frames,proposals,opts);
const rank=proposals.map(p=>{const xy=[p.x+p.vx*dt,p.y+p.vy*dt];return {xy,score:response(last,...xy,k,noise)};}).filter(p=>Number.isFinite(p.score)).sort((a,b)=>b.score-a.score);
const best=rank[0],rival=best&&rank.find(p=>Math.hypot(p.xy[0]-best.xy[0],p.xy[1]-best.xy[1])>2);
const single=best&&best.score>=5&&(!rival||best.score-rival.score>=.5)?best:null;
console.log(JSON.stringify({sequence,single}));
