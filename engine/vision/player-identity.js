'use strict';
// Four persistent anonymous player IDs. Score, expected service order and
// expected side changes never participate in association.
const finite=Number.isFinite,dist=(a,b)=>Math.hypot(...a.map((x,i)=>x-b[i]));
const perm=xs=>xs.length?xs.flatMap(x=>perm(xs.filter(y=>y!==x)).map(p=>[x,...p])):[[]];
const orders=perm([0,1,2,3]);
function createPlayerIdentity({maxAppearanceDistance=.25,minMargin=.08,maxSpeed=10,positionSlack=.35,maxMotionGap=.6,minStableSamples=3,appearanceMemory=1,updateMargin=.20,updateDistance=.18}={}){
 let roster=null,last=-Infinity,lastGood=null,stable=0,stableMapping=null,frames=0;
 const counts={missing_descriptors:0,incomplete_players:0,ambiguous:0,uninitialized:0,conditional:0};
 const valid=p=>Array.isArray(p?.xy)&&p.xy.length===2&&p.xy.every(finite)&&p.xy[0]>=0&&p.xy[0]<=10&&p.xy[1]>=0&&p.xy[1]<=20&&[-1,1].includes(p.side)&&Math.sign(p.xy[1]-10)===p.side;
 const descriptor=p=>Array.isArray(p.appearance)&&p.appearance.length>0&&p.appearance.every(finite)&&Math.hypot(...p.appearance)>.001;
 const result=(status,extra={})=>({status,...extra,confirmed:false,identityCertified:false,scoreEligible:false});
 function step(f){
  if(!finite(f?.t)||f.t<=last)throw Error('nonmonotonic player clock');
  last=f.t;frames++;
  const ps=f.players;
  const fail=reason=>{counts[reason]++;stable=0;stableMapping=null;return result('review',{reason,players:[]});};
  if(!Array.isArray(ps)||ps.length!==4||!ps.every(valid))return fail('incomplete_players');
  if(!ps.every(descriptor)||new Set(ps.map(p=>p.appearance.length)).size!==1)return fail('missing_descriptors');
  if(!roster){
   if(ps.filter(p=>p.side===-1).length!==2)return fail('uninitialized');
   // Initial assignment is an anonymous observed formation, not proof of
   // match start or actual team membership.
   roster=ps.slice().sort((a,b)=>a.side-b.side||a.xy[0]-b.xy[0]).map((p,i)=>({id:'player-'+i,team:p.side===-1?0:1,appearance:p.appearance.slice(),bank:[p.appearance.slice()],xy:p.xy.slice()}));
   lastGood=f.t;counts.conditional++;
   return result('initial_formation',{players:roster.map(p=>({id:p.id,team:p.team,xy:p.xy.slice(),side:Math.sign(p.xy[1]-10)})),nearTeam:null});
  }
  if(ps.some(p=>p.appearance.length!==roster[0].appearance.length))return fail('missing_descriptors');
  const dt=f.t-lastGood,motion=dt<=maxMotionGap;
  const ranked=orders.map(order=>{
   let cost=0,ok=true;
   for(let i=0;i<4;i++){const a=roster[i],b=ps[order[i]],d=Math.min(...a.bank.map(v=>dist(v,b.appearance))),m=dist(a.xy,b.xy);if(d>maxAppearanceDistance||motion&&m>maxSpeed*dt+positionSlack)ok=false;cost+=d+(motion?.03*m:0);}
   return {order,cost,ok};
  }).filter(x=>x.ok).sort((a,b)=>a.cost-b.cost);
  if(!ranked.length||ranked.length>1&&ranked[1].cost-ranked[0].cost<minMargin)return fail('ambiguous');
  const best=ranked[0],linked=roster.map((p,i)=>({id:p.id,team:p.team,side:ps[best.order[i]].side,xy:ps[best.order[i]].xy.slice()}));
  for(let i=0;i<4;i++){
   const a=roster[i],b=ps[best.order[i]];
   // Fixed initial anchor; bounded additional exemplars only from recent,
   // unique, motion-consistent matches. Never learn across an occlusion gap.
   const gap=ranked[1]?ranked[1].cost-best.cost:Infinity;
   if(appearanceMemory>1&&motion&&gap>=updateMargin&&dist(a.appearance,b.appearance)<=maxAppearanceDistance&&Math.min(...a.bank.map(v=>dist(v,b.appearance)))<=updateDistance){
    a.bank.push(b.appearance.slice());if(a.bank.length>appearanceMemory)a.bank.splice(1,1);
   }
   a.xy=linked[i].xy.slice();
  }
  lastGood=f.t;counts.conditional++;
  const near=linked.filter(p=>p.side===-1),far=linked.filter(p=>p.side===1);
  const mapping=near.length===2&&far.length===2&&near[0].team===near[1].team&&far[0].team===far[1].team&&near[0].team!==far[0].team?near[0].team:null;
  if(mapping===null){stable=0;stableMapping=null;}else if(mapping===stableMapping&&dt<=maxMotionGap)stable++;else{stable=1;stableMapping=mapping;}
  return result('conditional_association',{players:linked,nearTeam:stable>=minStableSamples?mapping:null,stableSamples:stable,appearanceMargin:ranked[1]?ranked[1].cost-best.cost:null});
 }
 return {step,report:()=>({frames,counts:{...counts},rosterInitialized:!!roster,lastGood,identityCertified:false,scoreEligible:false})};
}
module.exports={createPlayerIdentity};
