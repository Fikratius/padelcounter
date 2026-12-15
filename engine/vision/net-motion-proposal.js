'use strict';
// Independent advisory lane inspired by direction/deceleration heuristics.
// No upstream code copied, no disappearance-only award or identity proof.
const {uniqueStereo,valid}=require('./ray-flight');
const norm=a=>Math.hypot(...a);
function createNetMotionProposal(){
 let prev=null,approach=null,last=-Infinity,lastEmit=-Infinity;
 const events=[],counts={approaches:0,proposals:0,oppositeVeto:0};
 function push(f){
  if(!Number.isFinite(f.t)||f.t<=last||!Number.isFinite(f.readyAt)||f.readyAt<f.t)throw Error('invalid clock');last=f.t;
  if(approach&&f.t-approach.t>.6)approach=null;
  const rs=(f.candidates??[]).filter(r=>valid(r)&&r.provenance==='input_ray'&&!r.predicted&&Number.isFinite(r.readyAt)&&r.readyAt>=f.t&&r.readyAt<=f.readyAt);
  if(approach&&rs.some(r=>r.side!==approach.side)){counts.oppositeVeto++;approach=null;}
  const st=rs.length===2&&new Set(rs.map(r=>r.camera)).size===2?uniqueStereo(rs):null;
  if(!st||st.sigma>.25)return null;
  const q={t:f.t,xyz:st.xyz,side:rs[0].side,ids:rs.map(r=>r.observationId)};
  const dt=prev?q.t-prev.t:Infinity,v=prev&&prev.side===q.side&&dt>=.009&&dt<=.12?q.xyz.map((x,j)=>(x-prev.xyz[j])/dt):null;
  const old=prev;prev=q;
  if(!v)return null;
  const y=Math.abs(q.xyz[1]-10),speed=norm(v),toward=-q.side*v[1];
  if(approach&&approach.side===q.side&&q.t>approach.t&&y<=1.2&&q.xyz[2]<=1.05&&speed<=40&&
    (toward<-.5||Math.abs(v[1])<=.75&&speed<=2.5)&&q.t-lastEmit>1){
   const e={id:'net-motion:'+events.length,kind:'net_motion_candidate',t:q.t,readyAt:f.readyAt,side:q.side,
     approachTime:approach.t,approachVelocity:approach.v,postVelocity:v,xyz:q.xyz,observationIds:[...new Set([...approach.ids,...old.ids,...q.ids])],
     reason:'approach_then_slow_or_reverse_near_net',alternatives:['net_drop','racket_or_floor_contact','different_ball','continued_rally'],confirmed:false,scoreEligible:false,winnerSide:null};
   events.push(e);counts.proposals++;lastEmit=q.t;approach=null;return e;
  }
  if(y<=1.5&&toward>=2&&speed<=40){
   const d=y/toward,z=q.xyz[2]+d*v[2]-4.905*d*d;
   if(d<=.4&&z>=-.1&&z<=1.05){approach={...q,v,ids:[...old.ids,...q.ids]};counts.approaches++;}
  }
  return null;
 }
 return {push,report:()=>({counts:{...counts},events:events.slice(),scoreEligible:false})};
}
module.exports={createNetMotionProposal};
