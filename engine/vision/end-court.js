'use strict';
// Offline end-camera observations. No score, timestamps of points or player identities are inputs.
// The local calibration uses 960x540 working coordinates. y increases towards the near team.
const dist=(a,b)=>Math.hypot(a.x-b.x,a.y-b.y);
const mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
const rnd=x=>Math.round(x*1000)/1000;
const inTime=(a,start,end)=>a.filter(v=>v[0]>=start&&v[0]<end);
function trackPixels(rows){
 const tracks=[];
 let live=[];
 for(const [t,,,candidates] of rows){
  live=live.filter(tr=>t-tr.at(-1).t<=.105);
  for(const [x,y,size,cb,contrast] of candidates){
   if(cb>126||contrast<45||size>(cb<=110&&y>250?230:140))continue;
   const p={t,x,y,size,cb,contrast};
   let best=null,low=Infinity;
   for(const tr of live){
    const prev=tr.at(-1),earlier=tr.at(-2),dt=t-prev.t;
    if(dt<.015)continue;
    const dx=(x-prev.x)/dt,dy=(y-prev.y)/dt;
    const vx=earlier?(prev.x-earlier.x)/(prev.t-earlier.t):0;
    const vy=earlier?(prev.y-earlier.y)/(prev.t-earlier.t):0;
    const residual=Math.hypot(dx-vx,dy-vy);
    if(earlier?residual>240+.35*Math.hypot(dx,dy):residual>1500)continue;
    const cost=residual+2700*dt+15*Math.abs(prev.cb-cb);
    if(cost<low){low=cost;best=tr;}
   }
   if(!best){best=[];live.push(best);tracks.push(best);}
   best.push(p);
  }
 }
 return tracks.filter(tr=>tr.length>=4);
}

function flights(rows){
 const shots=[];
 for(const tr of trackPixels(rows)){
  // A local arc can change direction within a track. Keep fast crossings, including a lob
  // that leaves the top of the frame. Reject a bright slow object moving with a shoe.
  for(let i=0;i<tr.length-3;i++){
   const a=tr[i];
   let best=null;
   for(let j=i+3;j<tr.length&&tr[j].t-a.t<=.7;j++){
    const b=tr[j],dy=b.y-a.y,dt=b.t-a.t;
    if(Math.abs(dy)<67||Math.abs(dy)/dt<200)continue;
    const part=tr.slice(i,j+1);
    const cb=mean(part.map(p=>p.cb)),contrast=mean(part.map(p=>p.contrast));
    if(cb>120||contrast<65)continue;
    const path=part.slice(1).reduce((s,q,k)=>s+dist(q,part[k]),0);
    if(dist(a,b)<.83*path)continue;
    best={a,b,count:j-i+1,dy,cb:rnd(cb),contrast:rnd(contrast),speed:rnd(dist(a,b)/dt),direction:Math.sign(dy),j};
   }
   if(best){shots.push(best);i=best.j-1;}
  }
 }
 return shots.sort((a,b)=>a.a.t-b.a.t);
}
// The preset can identify a far-side service. Require readiness before the shot,
// a sound followed by a central incoming crossing, and separation from play.
// Do not use the expected point count or alternate sides to manufacture starts.
function serviceStarts(data,shots){
 const {rows,midX,netY,audio}=data,out=[];
 let last=-Infinity;
 for(const {a,b,count,dy} of shots){
  const idle=a.t-last;
  last=Math.max(last,b.t);
  if(idle<5||count<6||Math.abs(a.x-midX)>110||a.y>netY+10||b.y<netY+55||dy<90)continue;
  const before=inTime(rows,a.t-2,a.t-.2);
  if(before.length<20)continue;
  const baseline=[8,9].map(i=>Math.round(mean(before.map(p=>p[2][i]))));
  if(Math.min(...baseline)<300||baseline[0]+baseline[1]<2000)continue;
  const peak=inTime(audio,a.t-.9,a.t).at(-1);
  if(!peak)continue;
  out.push({t:peak[0],crossing:[a.t,b.t],receiver:b.x>midX?'right':'left',baseline});
 }
 return out;
}

function nearNetStop(shot,rows,netY){
 const {a,b,direction}=shot;
 if(direction>=0||a.y<netY+55||b.y<netY-5||b.y>netY+20)return null;
 // A dip back to the hitter's side close to the tape. A disappearing
 // detection by itself cannot diagnose a net error.
 const fall=[];
 let prev=b;
 for(const [t,,,cs] of inTime(rows,b.t+.01,b.t+.37)){
  const next=cs.find(([x,y,n,u,k])=>n<38&&u<=127&&k>=55&&Math.abs(x-b.x)<20&&
    Math.abs(x-prev.x)<7&&y>=prev.y-2&&y-prev.y<12);
  if(next)fall.push(prev={x:next[0],y:next[1],t});
 }
 if(fall.length<4||prev.y-b.y<12)return null;
 return {t:prev.t,winnerSide:1,reason:'near_net_drop',confidence:'medium',
  evidence:{returnAt:a.t,tape:[b.x,b.y],drop:[prev.x,prev.y],observations:fall.length}};
}

// Reacquire a lob lost above the picture. Native pixels, y=128 is the
// calibrated rear seam. Require a coherent descending run before a turn.
function rearTurn(shot,rear){
 if(shot.direction>=0||shot.b.y>32||shot.dy>-70)return null;
 const frames=inTime(rear,shot.b.t+.3,shot.b.t+3.3);
 for(let i=0;i<frames.length;i++){
  for(const [x,y,d,n] of frames[i][1]){
   if(y>21||d<55||n>65)continue;
   const tr=[{x,y,t:frames[i][0]}];
   for(let j=i+1;j<frames.length;j++){
    const [t,cs]=frames[j],p=tr.at(-1),q=tr.at(-2);
    if(t-p.t>.081)break;
    const step=(t-p.t)*30;
    const dx=q?(p.x-q.x)/(p.t-q.t)/30:0,dy=q?(p.y-q.y)/(p.t-q.t)/30:11;
    const cost=([x,y])=>Math.hypot((x-p.x)/step-dx,(y-p.y)/step-dy);
    const c=cs.filter(([x,y,d,n])=>n<70&&d>=45&&Math.abs(x-p.x)<11*step&&
      y-p.y>=4*step&&y-p.y<=24*step).sort((a,b)=>cost(a)-cost(b))[0];
    if(!c)continue;
    const current={x:c[0],y:c[1],t};
    // A lateral reversal with continued downward motion above the floor.
    if(tr.length>=6&&p.y>50&&p.y<117&&Math.abs(p.x-x)>14&&
       (current.x-p.x)*Math.sign(p.x-x)<-4){
     const follow=frames.slice(j+1,j+3).some(([t,cs])=>cs.some(([xx,yy,k,n])=>
       k>50&&n<65&&yy>current.y&&yy<current.y+35&&(xx-current.x)*Math.sign(p.x-x)<-3&&Math.abs(xx-current.x)<35));
     if(follow)return {t:p.t,winnerSide:1,reason:'near_lob_side_wall_first',confidence:'medium',
      evidence:{returnAt:shot.a.t,entry:[x,y],turn:[p.x,p.y],after:[current.x,current.y],observations:tr.length+1}};
    }
    tr.push(current);
   }
   const turn=tr.at(-1);
   if(tr.length<7||turn.y<118)continue;
   const bounce=frames.filter(([t,cs])=>t>turn.t&&t-turn.t<=.2&&cs.some(([xx,yy,k,n])=>
     Math.abs(xx-turn.x)<14&&yy<=turn.y-6&&yy>turn.y-48&&k>=50&&n<=65));
   if(bounce.length<3)continue;
   const seam=Math.abs(turn.y-128)<=10;
   // At the seam the order of wall and floor is ambiguous. A weak
   // wall-first hypothesis requires a change in horizontal direction too.
   const reversal=bounce.some(([,cs])=>cs.some(([xx,yy,k,n])=>
    (xx-turn.x)*Math.sign(turn.x-x)<-3&&Math.abs(xx-turn.x)<14&&yy<=turn.y-8&&yy>turn.y-48&&k>=50&&n<=65));
   if(seam&&!reversal)continue;
   return {t:turn.t,winnerSide:seam?1:-1,confidence:'low',
    reason:seam?'near_lob_seam_turn':'deep_floor_no_reply',
    evidence:{returnAt:shot.a.t,entry:[x,y],turn:[turn.x,turn.y],observations:tr.length+bounce.length}};
  }
 }
 return null;
}

// Follow a fast arrival through its local maximum and require a rebound.
// Working pixels. This is a projected floor cue, not a stereo contact.
function nearBounce({a,b,direction},rows,netY){
 if(direction<0||a.y>netY+15||b.y<netY+50||b.y>440)return null;
 const tr=[b];
 for(const [t,,,cs] of inTime(rows,b.t+.01,b.t+.42)){
  const prev=tr.at(-1),dt=t-prev.t;
  if(dt>.112)break;
  const cost=([x,y])=>Math.hypot(x-prev.x,y-prev.y);
  const c=cs.filter(c=>c[2]<=65&&c[3]<127&&c[4]>=60&&cost(c)<dt*520).sort((a,b)=>cost(a)-cost(b))[0];
  if(c)tr.push({t,x:c[0],y:c[1]});
 }
 const p=tr.reduce((a,b)=>a.y>b.y?a:b);
 if(tr.length<5||tr.filter(q=>q.t>p.t&&q.y<=p.y-6).length<3)return null;
 return p;
}

// A weak stopping cue. A hit with a detectable transient reaches the
// receiving half. The next soft flight occurs in audio silence and the
// receiving pair slow down. A live return is still an alternative.
function attackThenReset(shot,shots,data){
 const {audio,rows,netY}=data;
 if(shot.speed<350||shot.count<5)return null;
 const hit=inTime(audio,shot.a.t-.95,shot.a.t+.02).at(-1);
 if(!hit)return null;
 const p=nearBounce(shot,rows,netY);
 if(!p||inTime(audio,p.t-.15,p.t+3.8).length)return null;
 const soft=shots.find(q=>q.a.t>p.t+.12&&q.a.t<p.t+1.15&&q.direction<0&&
   q.speed<430&&q.a.y>=p.y&&q.b.y<netY&&Math.abs(q.a.x-p.x)<190);
 if(!soft||shots.some(q=>q.a.t>soft.b.t&&q.a.t<p.t+3.8))return null;
 const movement=(a,b)=>mean(inTime(rows,a,b).map(([,m])=>m[2]+m[3]));
 const before=movement(p.t-.5,p.t+.6),after=movement(p.t+2,p.t+3.7);
 if(!(before>1000&&after<.7*before))return null;
 return {t:p.t,winnerSide:1,reason:'attack_then_quiet_reset',confidence:'low',
  alternative:'live_soft_return',evidence:{impact:hit[0],bounce:[p.x,p.y],
   speed:shot.speed,softFlightAt:soft.a.t,softSpeed:soft.speed,nearMotionRatio:rnd(after/before)}};
}

// Short returns can fall below the normal flight length threshold.
// Work backwards from a stationary drop at the net. The sign of the
// preceding approach is the only side cue here.
function shortNetDrops(rows,netY){
 const out=[];
 for(let i=0;i<rows.length;i++){
  const [t,,,cs]=rows[i];
  for(const [x,y,n,u,k] of cs){
   if(Math.abs(y-netY)>6||n>25||u>126||k<65)continue;
   if(out.some(e=>Math.abs(t-e.t)<.5))continue;
   let p={x,y,t},drop=0;
   for(let j=i+1;j<rows.length&&rows[j][0]<t+.38;j++){
    const [ts,,,ps]=rows[j];
    if(ts-p.t>.081)break;
    const c=ps.find(([a,b,n,u,k])=>Math.abs(a-x)<9&&n<=25&&u<=129&&k>=55&&
      b-p.y>=-2&&b-p.y<12&&Math.abs(a-p.x)<5&&b<netY+36);
    if(c){p={t:ts,x:c[0],y:c[1]};drop++;}
   }
   if(drop<6||p.y<netY+23)continue;
   for(const side of [-1,1]){
    let prev={x,y,t},count=0;
    for(let j=i-1;j>=0&&rows[j][0]>t-.45;j--){
     const [ts,,,ps]=rows[j],dt=prev.t-ts;
     if(dt>.081)break;
     const c=ps.filter(([a,b,n,u,k])=>n<70&&u<=129&&k>55&&
       (prev.y-b)*side>=0&&(prev.y-b)*side<550*dt&&Math.abs(a-prev.x)<320*dt)
       .sort((a,b)=>Math.hypot(a[0]-prev.x,a[1]-prev.y)-Math.hypot(b[0]-prev.x,b[1]-prev.y))[0];
     if(c){prev={t:ts,x:c[0],y:c[1]};count++;}
     if(count>=5&&Math.abs(prev.y-y)>40)break;
    }
    if(count<5||Math.abs(prev.y-y)<40)continue;
    out.push({t:p.t,winnerSide:-side,reason:side>0?'far_net_drop':'near_net_drop',confidence:'medium',
     evidence:{returnAt:prev.t,entry:[prev.x,prev.y],tape:[x,y],drop:[p.x,p.y],observations:count+drop+1}});
   }
  }
 }
 return out;
}

// Large incoming ball grows right up to the frame boundary and
// reappears there moving away, with no preceding visible floor bounce.
// A floor-first contact off screen cannot be excluded from this view.
function followGlassReturn(back,rows,rear,netY){
 // After the reflected ball slows, look for a new acceleration from the
 // same position across the net. This vetoes a premature glass call.
 const path=[back.b];
 for(const [t,,,cs] of inTime(rows,back.b.t+.01,back.b.t+1)){
  const p=path.at(-1),dt=t-p.t;
  if(dt>.081)break;
  const c=cs.find(([x,y,n,u,k])=>k>60&&u<=128&&n<=80&&Math.abs(x-p.x)<430*dt&&
   y<=p.y+1&&y>p.y-850*dt);
  if(c)path.push({t,x:c[0],y:c[1]});
  if(path.at(-1).y<90)break;
 }
 if(path.length<7||path.at(-1).y>netY-10||!path.some((p,i)=>i&&(path[i-1].y-p.y)/(p.t-path[i-1].t)>460))return null;
 const first=path.find((p,i)=>i>1&&i+2<path.length&&p.y<netY-10&&
   Math.abs(path[i-1].y-p.y)<1.5&&p.y-path[i+2].y>6);
 if(!first)return {continued:true};
 const tr=[{x:first.x*2,y:first.y*2,t:first.t}];
 for(const [t,cs] of inTime(rear,first.t+.01,first.t+1.4)){
  const p=tr.at(-1),dt=t-p.t;
  if(dt>.105)break;
  const c=cs.filter(([x,y,d,n])=>n<55&&d>=55&&Math.abs(x-p.x)<110*dt&&Math.abs(y-p.y)<420*dt)
   .sort((a,b)=>Math.abs(a[0]-p.x)-Math.abs(b[0]-p.x))[0];
  if(c)tr.push({t,x:c[0],y:c[1]});
 }
 const apex=tr.reduce((a,b)=>a.y<b.y?a:b);
 if(tr.length<15||apex.y>first.y*2-30)return {continued:true};
 const second=tr.find((p,i)=>i>0&&p.t>apex.t+.15&&p.y>140&&p.y>apex.y+28&&
  p.y>tr[i-1].y&&tr.slice(i+1,i+5).filter(q=>q.y<p.y-1).length>=3);
 if(!second)return {continued:true};
 return {t:second.t,winnerSide:-1,reason:'returned_then_far_bounces',confidence:'medium',
  evidence:{returnAt:back.b.t,first:{t:first.t,x:first.x*2,y:first.y*2},apex,second,
   coordinateWidth:1920,observations:tr.length+path.length-1}};
}

function nearGlassTurn(incoming,play,data){
 const {a,b,direction,count}=incoming;
 if(direction<0||a.y>100||b.y<340||b.size<75||count<7||b.cb>110)return null;
 const back=play.find(q=>q.a.t>b.t&&q.a.t-b.t<.55&&q.direction<0&&q.a.y>480&&
   q.a.size>35&&q.a.cb<110&&q.count>=8&&q.dy<-170&&Math.abs(q.a.x-b.x)<130);
 if(!back)return null;
 const reply=followGlassReturn(back,data.rows,data.rear,data.netY);
 if(reply)return reply.continued?null:reply;
 return {t:back.a.t,winnerSide:-1,confidence:'low',reason:'near_glass_no_visible_floor',
   alternative:'unseen_floor_first',evidence:{entry:[a.x,a.y],exit:[b.x,b.y],return:[back.a.x,back.a.y],
    missingSeconds:rnd(back.a.t-b.t),inSize:b.size,backSize:back.a.size,observations:count+back.count}};
}

function analyzeEndCourt(data){
 const {start,end,rows,rear,netY}=data;
 if(data.schema!=='court-pixels-v1'||data.preset!=='dark-court-end-16x9'||
    !Number.isFinite(start)||!Number.isFinite(end)||!(start>=0&&end>start)||
    data.midX!==460||netY!==116||data.featureWidth!==960||
    JSON.stringify(data.mask)!=='[0,0,0.301,0.235]'||
    !Array.isArray(rows)||!rows.length||rear?.length!==rows.length||!Array.isArray(data.audio)||
    rows.some(([t],i)=>!Number.isFinite(t)||t<start||t>=end||t!==rear[i][0]||(i&&rows[i-1][0]>=t)))
  throw Error('invalid end-camera observations');
 const shots=flights(rows);
 const starts=serviceStarts(data,shots);
 return starts.map((serve,i)=>{
  const limit=starts[i+1]?.t??end;
  const play=shots.filter(q=>q.a.t>=serve.crossing[0]&&q.b.t<limit);
  const candidates=[],vetoed=[];
  const signals=play.filter(s=>s.a.t>=serve.crossing[1]).map(s=>nearNetStop(s,rows,netY)??
    rearTurn(s,rear)??nearGlassTurn(s,play,data)??attackThenReset(s,play,data)).filter(Boolean);
  for(const drop of shortNetDrops(inTime(rows,serve.crossing[1],limit),netY)){
   if(!signals.some(e=>e.reason===drop.reason&&Math.abs(e.t-drop.t)<.45))signals.push(drop);
  }
  for(const e of signals){
   if(!e||e.t>=limit)continue;
   // A localised fall down the net is stronger than a hypothesised wall
   // contact. A ball pick-up several seconds later can start a new flight.
   const horizon=e.reason.endsWith('_net_drop')?2.5:4;
   if(e.t+horizon>limit){vetoed.push({...e,veto:'insufficient_followup'});continue;}
   const resumed=play.find(q=>q.a.t>e.t+.05&&q.a.t<e.t+horizon&&q.a.t!==e.evidence.softFlightAt&&
     !(e.reason==='near_glass_no_visible_floor'&&q.direction<0&&q.a.t-e.t<.15));
   if(resumed){vetoed.push({...e,veto:'play_continued',resumedAt:resumed.a.t});continue;}
   candidates.push(e);
  }
  const gap=rows.some(([t],j)=>j&&t>=serve.t&&t<limit&&t-rows[j-1][0]>.15);
  const outcome=!gap&&candidates.length===1?candidates[0]:null;
  // The audio noise floor is measured over the entire input window.
  // Do not present a local cue timestamp as the time of a live decision.
  const readyAt=end;
  return {start:serve.t,serve,readyAt,flights:play.length,vetoed,
    ...(outcome??{winnerSide:null,t:null,reason:gap?'coverage_gap':candidates.length?'multiple_endings':'no_clear_ending',candidates})};
 });
}

module.exports={flights,trackPixels,serviceStarts,nearNetStop,shortNetDrops,nearGlassTurn,rearTurn,nearBounce,attackThenReset,analyzeEndCourt};
