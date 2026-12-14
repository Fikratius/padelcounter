'use strict';
const {judgeRally}=require('../engine/rally/fip-rally');
const {judgeService}=require('../engine/rally/fip-service');
const {replayVerifiedPoint}=require('../engine/integration/mht-fip');
function run(){
 let seed=873211;const rand=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296;};
 const rally=[
 ['own_ground',[['ground',-1]],1],
 ['net_own',[['net_ball',0],['ground',-1]],1],
 ['net_over',[['net_ball',0],['ground',1]],null],
 ['direct_glass',[['wall',1]],1],
 ['glass_after_bounce',[['ground',1],['wall',1]],null],
 ['own_glass',[['wall',-1],['ground',1]],null],
 ['own_fence',[['fence',-1]],1],
 ['double_bounce',[['ground',1],['ground',1]],-1],
 ['return',[['cross_net',1],['racket',1],['ground',1]],-1],
 ['player_net',[['player_net_contact',1]],-1]];
 const base={confirmed:true,coverageComplete:true,receiverReady:true,receiverAttemptedReturn:false,feetLegal:true,preHitBounceLegal:true,preHitBallInBox:true,heightLegal:true,footGrounded:true,missedIntentionalSwing:false,netTouched:false,playerHitAfterNet:false,serverTeamBodyHit:false,receiverHitBeforeBounce:false,firstBounce:'correct_box',fenceBeforeSecondBounce:false,directDoorExit:false};
 const service=[['legal',{},'legal'],['feet',{feetLegal:false},'fault'],['height',{heightLegal:false},'fault'],['bounce',{firstBounce:'wrong_box'},'fault'],['net',{netTouched:true},'let'],['fence',{fenceBeforeSecondBounce:true},'fault'],['not_ready',{receiverReady:false},'let'],['receiver_contact',{receiverHitBeforeBounce:true},'server_point'],['net_fence',{netTouched:true,fenceBeforeSecondBounce:true},'fault'],['prebounce',{preHitBounceLegal:false},'fault']];
 const result={seed:873211,formal:{},pipeline:{},total:0};
 function record(group,key,want,got){const r=group[key]??={cases:0,correct:0,review:0,wrong:0,expectedReview:0,unexpectedReview:0};r.cases++;result.total++;if(want==='review')r.expectedReview++;if(got==='review'){r.review++;if(want!=='review')r.unexpectedReview++;}if(got===want)r.correct++;else if(got!=='review'||want==='review')r.wrong++;}
 for(let i=0;i<40000;i++){
  const [name,seq,winner]=rally[i%10],m=rand()<.5?-1:1,damage=Math.floor(i/10)%4;
  const ballId='b'+i;let t=rand()*2;const events=seq.map(([kind,side])=>({kind,side:side*m,ballId,t:t+=.05+rand(),confirmed:true,legalContact:true}));
  let coverage=true;if(damage===1)coverage=false;if(damage===2)events[0].confirmed=false;if(damage===3)events[0].ballId='other';
  const d=judgeRally({lastHitter:-m,ballId,coverageComplete:coverage,events});
  record(result.formal,'rally/'+name+'/'+damage,damage?'review':winner===null?'live':String(winner*m),d.status==='terminal'?String(d.winnerSide):d.status);
 }
 for(let i=0;i<40000;i++){
  const [name,patch,want]=service[i%10],damage=Math.floor(i/10)%4,f={...base,...patch};
  if(damage===1)f.coverageComplete=false;if(damage===2)f.confirmed=false;if(damage===3){f.receiverReady=undefined;f.receiverAttemptedReturn=undefined;}
  record(result.formal,'service/'+name+'/'+damage,damage?'review':want,judgeService(f).status);
 }
 const cfgs=[{name:'clean',noise:0,drop:0,clutter:0,bias:0,skew:0,block:false},{name:'noise_dropout',noise:.03,drop:.15,clutter:.15,bias:0,skew:0,block:false},{name:'burst_occlusion',noise:.04,drop:.1,clutter:.2,bias:0,skew:0,block:true},{name:'clock_bias',noise:.02,drop:.05,clutter:.1,bias:.18,skew:.04,block:false}];
 for(let i=0;i<20000;i++){
  const cfg=cfgs[Math.floor(i/5000)],m=i%4>=2?-1:1,own=i%2===0,side=own?-m:m,y=10+side*2,hitter=-m,t=.2;
  const frames=[],blockStart=.12+rand()*.1;
  for(let j=0;j<=16;j++){const u=j*.02-t,xyz=[5,y+3*u*m,.0325+Math.abs(u)*3],candidates=[];
   if(rand()>=cfg.drop&&!(cfg.block&&j*.02>=blockStart&&j*.02<blockStart+.1))candidates.push({xyz:xyz.map((x,k)=>x+(rand()*2-1)*cfg.noise+(k===0?cfg.bias:0)),sep:.02,score:.95,smooth:3});
   if(rand()<cfg.clutter)candidates.push({xyz:[2+rand()*6,3+rand()*14,.5+rand()*2],sep:.04,score:.8,smooth:3});
   frames.push({t:j*.02,frame:j,candidates});
  }
  const missing=i%20===0;
  const w={kind:'ground',side,t:t+cfg.skew,readyAt:.36,xyz:[5,y,.0325],ballId:'b',confirmed:true,source:'independent_verified_sensor'};
  const q=replayVerifiedPoint({frames,witnesses:missing?[]:[w],lastHitter:hitter,ballId:'b',coverageComplete:!missing});
  const d=q.decision;record(result.pipeline,cfg.name,missing?'review':own?String(m):'live',d.status==='terminal'?String(d.winnerSide):d.status);
  const r=result.pipeline[cfg.name];r.frames=(r.frames||0)+frames.length;r.checks=(r.checks||0)+q.stats.checks;r.peak=Math.max(r.peak||0,q.stats.peak);r.retained=Math.max(r.retained||0,q.stats.retained);
 }
 return result;
}
module.exports={run};
if(require.main===module)console.log(JSON.stringify(run(),null,2));
