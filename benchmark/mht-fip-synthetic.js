'use strict';
const {replayVerifiedPoint}=require('../engine/integration/mht-fip');
function benchmark(){
 let seed=9341;const rand=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;};
 const cases=[{kind:'ground',side:-1,y:8,winner:1},{kind:'ground',side:1,y:12,winner:null}];
 const configs=[{name:'clean',noise:0,drop:0,clutter:0,witnessDrop:0},{name:'moderate',noise:.02,drop:.1,clutter:.1,witnessDrop:.05},{name:'heavy',noise:.06,drop:.3,clutter:.35,witnessDrop:.2},{name:'coverage_missing',noise:0,drop:0,clutter:0,witnessDrop:1}];
 const results=[];
 for(const cfg of configs){
  const r={name:cfg.name,cases:1000,correct:0,wrong:0,review:0,correctTerminal:0,expectedTerminal:500,frames:0,checks:0,peak:0,retained:0};
  for(let i=0;i<1000;i++){
   const c=cases[i%2],mirror=i%4>=2?-1:1,side=c.side*mirror,y=10+(c.y-10)*mirror,hitter=-mirror,winner=c.winner===null?null:c.winner*mirror;
   const frames=[],t=.2;
   for(let j=0;j<=16;j++){
    const u=j*.02-t,xyz=[5,y+3*u*mirror,.0325+Math.abs(u)*3];
    const candidates=[];
    if(rand()>=cfg.drop)candidates.push({xyz:xyz.map(x=>x+(rand()*2-1)*cfg.noise),sep:.02,score:.95,smooth:3});
    if(rand()<cfg.clutter)candidates.push({xyz:[2+rand()*6,3+rand()*14,.5+rand()*2],sep:.04,score:.8,smooth:3});
    frames.push({t:j*.02,frame:j,candidates});
   }
   const missing=rand()<cfg.witnessDrop;
   const witnesses=missing?[]:[{kind:c.kind,side,t,readyAt:.32,xyz:[5,y,.0325],ballId:'b',confirmed:true,source:'independent_verified_sensor'}];
   const q=replayVerifiedPoint({frames,witnesses,lastHitter:hitter,ballId:'b',coverageComplete:!missing});
   const d=q.decision;
   if(d.status==='review')r.review++;else if((winner===null&&d.status==='live')||(d.status==='terminal'&&d.winnerSide===winner)){r.correct++;if(winner!==null)r.correctTerminal++;}else r.wrong++;
   r.frames+=frames.length;r.checks+=q.stats.checks;r.peak=Math.max(r.peak,q.stats.peak);r.retained=Math.max(r.retained,q.stats.retained);
  }
  results.push(r);
 }
 return results;
}
module.exports={benchmark};
if(require.main===module)console.log(JSON.stringify(benchmark(),null,2));
