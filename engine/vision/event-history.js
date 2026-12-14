'use strict';
// Research only: conditional event histories, never referee witnesses.
module.exports=(function sequenceModule(){
 const {triangulate}=require('../vision/tracker'),{contactCandidates}=require('../vision/contact-candidates');
 const K={ground_candidate:'ground',net_candidate:'net_ball',wall_or_fence_candidate:'boundary',possible_racket_candidate:'racket',floor:'ground',glass:'wall',net:'net_ball',racket:'racket',cross_net:'cross_net',ground:'ground',corner:'corner',wall:'wall',fence:'fence',exit:'exit',boundary:'boundary',net_ball:'net_ball'};
 const side=s=>s===1||s===-1,eps=1e-8,dist=(a,b)=>Math.hypot(...a.map((v,i)=>v-b[i]));
 const levels={primary_geometry:1.6,track_contact:.9,imm:.65,glass_fit:1.4,fixed_lag:1.5,retro_pixels:2.1,independent_racket:1.8};
 function event(raw,source){
  const kind=K[raw.kind],t=raw.t,readyAt=raw.readyAt,xyz=raw.xyz;
  if(!kind||!Number.isFinite(t)||!Number.isFinite(readyAt)||readyAt<t-eps||!Array.isArray(xyz)||xyz.length!==3||!xyz.every(Number.isFinite)||!Object.hasOwn(levels,source))return null;
  const [x,y,z]=xyz,s=side(raw.side)?raw.side:Math.sign(y-10);
  if(x<-.25||x>10.25||y<-.25||y>20.25||z<-.05||z>7)return null;
  if((kind==='ground'||kind==='corner')&&(z>.20||!side(s)||Math.abs(y-10)<.12))return null;
  if((kind==='wall'||kind==='fence'||kind==='boundary'||kind==='corner')&&(Math.min(Math.abs(x),Math.abs(x-10),Math.abs(y),Math.abs(y-20))>.35||!side(s)))return null;
  if(kind==='net_ball'&&(Math.abs(y-10)>.45||z>1.05))return null;
  if(kind==='cross_net'&&(!side(s)||Math.abs(y-10)>.15||z<.88))return null;
  if(kind==='racket'&&(!side(s)||z>3.5))return null;
  if(kind==='exit'&&(!['end','side','door'].includes(raw.route)||Math.min(Math.abs(x),Math.abs(x-10),Math.abs(y),Math.abs(y-20))>.10))return null;
  if(!['net_ball','cross_net'].includes(kind)&&s!==Math.sign(y-10))return null;
  return {kind,t,readyAt,xyz:xyz.slice(),side:s,...(kind==='exit'?{route:raw.route}:{}),source,strength:levels[source],confirmed:false,scoreEligible:false};
 }
 function collect({rows=[],trajectory=[],contacts=[],fixedLag=null,retrospective=null,racketContext=[],racketSigmaMultiplier=0,racketDiagnostics=null}={}){
  const out=[],points=[];
  const push=(r,s)=>{const e=event(r,s);if(e)out.push(e);};
  for(const f of rows){
   const raw=f.rayEvidence??[];
   // Crossing requires primary two-view observations at both ends, not a forecast.
   if(raw.length!==2||raw.some(r=>r.predicted||r.provenance!=='input_ray')||raw[0].side!==raw[1].side)continue;
   const q=triangulate(raw);if(!q||!side(raw[0].side)||Math.sign(q.position[0])!==raw[0].side)continue;
   points.push({t:f.t,readyAt:Math.max(f.t,f.readyAt??f.t,...raw.map(r=>r.readyAt??f.t)),xyz:[q.position[1]+5,q.position[0]+10,q.position[2]],sigma:q.sigma});
  }
  for(const p of contactCandidates(points,{racketSigmaMultiplier,racketDiagnostics}))push(p,'track_contact');
  for(let i=1;i<points.length;i++){
   const a=points[i-1],b=points[i],dt=b.t-a.t,sa=Math.sign(a.xyz[1]-10),sb=Math.sign(b.xyz[1]-10);
   if(dt<=0||dt>.12||!side(sa)||!side(sb)||sa===sb||Math.abs(a.xyz[1]-10)<=2*a.sigma||Math.abs(b.xyz[1]-10)<=2*b.sigma||dist(a.xyz,b.xyz)>45*dt)continue;
   const w=(10-a.xyz[1])/(b.xyz[1]-a.xyz[1]),xyz=a.xyz.map((x,j)=>x+w*(b.xyz[j]-x));xyz[1]=10;
   // This is a geometric crossing candidate, not proof of no net contact.
   if(xyz[2]-.0325-2*Math.max(a.sigma,b.sigma)>.88)push({kind:'cross_net',t:a.t+w*dt,readyAt:b.readyAt,xyz,side:sb},'primary_geometry');
  }
  for(const f of trajectory){
   for(const h of f.hypotheses??[]){
    if(h.event&&h.weight>=.08&&Number.isFinite(f.readyAt)&&f.readyAt>=h.event.t)push({...h.event,readyAt:f.readyAt},'imm');
   }
  }
  for(const c of contacts)push(c,'glass_fit');
  for(const c of fixedLag?.contacts??[])push(c,'fixed_lag');
  for(const c of retrospective?.contacts??[])push(c,'retro_pixels');
  // Racket context is only an additional observed cue, not proof of contact:
  // require an existing kinematic candidate close in time and space.
  for(const c of out.filter(e=>e.kind==='racket'))for(const r of racketContext){
   if(r.observed===true&&Number.isFinite(r.t)&&Number.isFinite(r.readyAt)&&r.readyAt>=r.t&&Array.isArray(r.xyz)&&r.xyz.length===3&&r.xyz.every(Number.isFinite)&&r.sigma>0&&r.sigma<=.1&&Math.abs(r.t-c.t)<=.025&&dist(r.xyz,c.xyz)<=.25)push({...c,readyAt:Math.max(c.readyAt,r.readyAt)},'independent_racket');
  }
  return out;
 }
 function groups(events,tolerance=.025){
  const sorted=events.slice().sort((a,b)=>a.t-b.t||b.strength-a.strength),out=[];
  for(const e of sorted){
   let g=out.at(-1);if(!g||e.t-g.start>tolerance+eps){g={start:e.t,alternatives:[]};out.push(g);}
   const same=g.alternatives.find(a=>a.kind===e.kind&&a.side===e.side&&dist(a.xyz,e.xyz)<=.35);
   if(!same){g.alternatives.push({...e,sources:[e.source]});continue;}
   // Same optical evidence can appear in many IMM frames and multiple fits.
   // Max strength, never sum; retain the provenance for debugging.
   const sources=[...new Set([...same.sources,e.source])];if(e.strength>same.strength)Object.assign(same,e);same.sources=sources;
  }
  return out;
 }
 function initial(lastHitter){return {hitter:lastHitter,bounces:0,crossed:false,terminal:null,events:[],rank:0,assumptions:[]};}
 function transition(h,e){
  if(h.terminal)return null;
  const q={...h,events:[...h.events,e],assumptions:h.assumptions.slice(),rank:h.rank+e.strength};
  const terminal=(winner,reason)=>{q.terminal={winnerSide:winner,reason,t:e.t,confirmed:false,scoreEligible:false};return q;};
  const prior=h.events.at(-1);
  if(prior&&e.t<=prior.t+eps)return null;
  if((e.kind==='ground'||e.kind==='corner')&&h.events.some(p=>(p.kind==='ground'||p.kind==='corner')&&e.t-p.t>=0&&e.t-p.t<.075))return null;
  if(h.events.some(p=>p.kind===e.kind&&p.side===e.side&&e.t-p.t>=0&&e.t-p.t<.06&&dist(p.xyz,e.xyz)<=.35))return null;
  if(e.kind==='cross_net'){if(e.side===-h.hitter)q.crossed=true;return q;}
  if(e.kind==='net_ball'){q.assumptions.push('net_touch_not_terminal');return q;}
  if(e.kind==='ground'||e.kind==='corner'){
   if(!h.bounces&&e.side===h.hitter)return terminal(-h.hitter,'own_ground');
   if(h.bounces)return terminal(h.hitter,'second_bounce');
   q.bounces=1;q.crossed=true;return q;
  }
  if(e.kind==='wall'||e.kind==='fence'){
   if(!h.bounces&&e.kind==='fence')return terminal(-h.hitter,'fence_before_legal_bounce');
   if(!h.bounces&&e.side===-h.hitter)return terminal(e.side,'direct_opponent_wall');
   return q;
  }
  if(e.kind==='exit'){
   if(!h.bounces)return terminal(-h.hitter,'exit_before_bounce');
   if(e.route==='end')return terminal(h.hitter,'end_wall_exit');
   q.assumptions.push('outside_authorization_unverified');
   return q;
  }
  if(e.kind==='racket'){
   // An optical impulse is not certified legal racket contact.
   q.assumptions.push('racket_legality_unverified');
   if(e.side===h.hitter)return terminal(-h.hitter,'repeat_team_hit_if_legal');
   if(!h.crossed&&!h.bounces)q.assumptions.push('crossing_unobserved');
   q.hitter=e.side;q.bounces=0;q.crossed=false;return q;
  }
  return null;
 }
 function rebuild(events,{lastHitter=null,beam=24,maxGroups=120}={}){
  if(!Number.isInteger(beam)||beam<6||beam>64||!Number.isInteger(maxGroups)||maxGroups<1||maxGroups>200||lastHitter!==null&&!side(lastHitter))throw Error('invalid sequence limits');
  const gs=groups(events);if(gs.length>maxGroups)return {status:'budget_exceeded',hypotheses:[],winnerSide:null,confirmed:false,scoreEligible:false};
  let hs=(side(lastHitter)?[lastHitter]:[-1,1]).map(initial),pruned=0;
  for(const g of gs){
   const next=[],max=Math.max(...g.alternatives.map(e=>e.strength));
   for(const h of hs){
    // No detection is itself a legitimate alternative, including a weak
    // false positive after a hypothesized terminal. Scores are heuristic.
    next.push({...h,rank:h.rank-.65*max});
    for(const a of g.alternatives){
     const choices=a.kind==='boundary'?['wall','fence'].map(kind=>({...a,kind,strength:a.strength-.2})): [a];
     for(const e of choices){const q=transition(h,e);if(q)next.push(q);}
    }
   }
   next.sort((a,b)=>b.rank-a.rank);
   // Reserve competing rule states so one attractive early contact does not
   // eliminate all alternate outcomes. Rebuild on every delayed update.
   const kept=[],states=new Set(),keys=new Set();
   const key=h=>h.events.map(e=>e.kind+':'+e.side+':'+e.t.toFixed(5)).join('/')+'#'+h.hitter+'#'+(h.terminal?.reason??'live');
   const add=h=>{const k=key(h);if(keys.has(k)||kept.length>=beam)return;keys.add(k);kept.push(h);};
   for(const h of next){const k=[h.hitter,h.bounces,h.crossed,h.terminal?.winnerSide??0,h.terminal?.reason??'live'].join('/');if(states.has(k))continue;states.add(k);add(h);if(kept.length>=Math.floor(beam/2))break;}
   for(const h of next){add(h);if(kept.length>=beam)break;}
   pruned+=Math.max(0,next.length-kept.length);hs=kept.sort((a,b)=>b.rank-a.rank);
  }
  const plausible=hs.filter(h=>h.rank>=hs[0].rank-3);
  const outcomes=[...new Set(plausible.map(h=>h.terminal?.winnerSide??null))];
  return {status:outcomes.length>1?'ambiguous':outcomes[0]===null?'live_hypothesis':'terminal_hypothesis',hypotheses:hs.map(h=>({...h,confirmed:false,scoreEligible:false})),plausibleOutcomes:outcomes,leadingOutcome:hs[0].terminal?.winnerSide??null,winnerSide:null,groups:gs.length,pruned,confirmed:false,scoreEligible:false};
 }
 function reconstruct(input,{asOf=Infinity,lag=.5,lastHitter=null,beam=24,maxGroups=120,rallyStart=-Infinity,rallyEnd=Infinity,offline=false}={}){
  if(!(lag>=.2&&lag<=.5)||Number.isNaN(asOf)||!(rallyStart<rallyEnd))throw Error('invalid event clock');
  const candidates=Array.isArray(input)?input.map(e=>event(e,e.source)).filter(Boolean):collect(input);
  const available=candidates.filter(e=>e.readyAt<=asOf+eps&&e.t>=rallyStart&&e.t<=rallyEnd),eligible=offline===true?available:available.filter(e=>e.readyAt-e.t<=lag+eps);
  const result=rebuild(eligible,{lastHitter,beam,maxGroups});
  return {...result,asOf:Number.isFinite(asOf)?asOf:null,offline:offline===true,lateOverLag:available.filter(e=>e.readyAt-e.t>lag+eps).length,lateExcluded:available.length-eligible.length,availableCandidates:eligible.length,coverageComplete:false,identityCertified:false};
 }
 return {collect,reconstruct,groups};
})();
