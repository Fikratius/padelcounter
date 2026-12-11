/* V9 — court-derived service evidence and a separate point state.
   Times and sides come from reconstructed camera observations, not the
   simulated match's scripted events or manual reference labels. */
function rallyPhaseBefore9(r, t) {
  const groups=[];
  for(const a of r){
    if(a.t>t)break;
    const side=Math.sign(a.p.x);
    if(Math.abs(a.p.x)<1.5||a.p.z<.24)continue;
    const g=groups.at(-1);
    if(!g||g.side!==side||a.t-g.last>.33)groups.push({side,first:a.t,last:a.t,rows:[a]});
    else{g.last=a.t;g.rows.push(a);}
  }
  const good=groups.filter(g=>g.rows.length>=3&&g.last-g.first>=.055&&
    Math.max(...g.rows.map(o=>o.p.x))-Math.min(...g.rows.map(o=>o.p.x))>=.55);
  let streak=1;
  for(let i=1;i<good.length;i++){
    const a=good[i-1],b=good[i];
    if(b.side!==a.side&&b.first-a.last<=2.1){if(++streak>=3)return true;}
    else if(b.first-a.last>2.1)streak=1;
  }
  return false;
}

function servePointState9(events) {
  const log=[];
  let faults=0, verifiedChain=true, server=null, lane=null, openedAt=null, decision=null, prev=null;
  for(const e of events){
    if(decision||openedAt!==null)break;
    if(server===null){server=e.side;lane=e.lane;}
    const ordered=!prev||e.prep>prev.readyAt+.15;
    prev=e;
    if(e.side!==server||e.lane!==lane||!ordered){
      verifiedChain=false;log.push({...e,state:'review',attempt:null}); continue;
    }
    const attempt=verifiedChain?faults+1:null;
    if(e.kind==='blank'){
      verifiedChain=false;
      log.push({...e,state:'review',attempt});
    }else if(e.kind==='let'){
      log.push({...e,state:'repeat',attempt}); // same attempt after a let
    }else if(e.kind==='valid'){
      if(verifiedChain)openedAt=e.readyAt;
      log.push({...e,state:verifiedChain?'live':'review',attempt});
    }else if(e.kind==='fault'){
      if(verifiedChain)faults++;
      log.push({...e,state:verifiedChain?(faults===2?'double-fault':'second-serve'):'review',attempt});
      if(verifiedChain&&faults===2)
        decision={winnerSide:-server,t:e.t,readyAt:e.readyAt,kind:'double-fault',reason:'Две подтверждённые ошибки подачи подряд'};
    }
  }
  return {log,faults,verifiedChain,openedAt,decision};
}

function serveEvidence9(r, events, ctx={}) {
  if(ctx.phase==='rally')return servePointState9([]);
  const out=[], fps=ctx.fps??60, interval=1/fps;
  let previousToss=-Infinity;
  for(const floor of events.filter(e=>e.type==='floor')){
    const f=r[floor.index], p=f.p, side=Math.sign(p.x);
    // A bounce behind the service line is not enough: require the almost
    // stationary prep rising there, then an abrupt outbound swing.
    if(Math.abs(p.x)<7.04||Math.abs(p.y)<.17||floor.t-previousToss<.50)continue;
    if(!out.length&&rallyPhaseBefore9(r,floor.t-.12))break;
    const up=r.slice(floor.index+1).filter(q=>q.t<f.t+.43);
    const stable=up.filter(q=>q.t<f.t+.35&&Math.hypot(q.p.x-p.x,q.p.y-p.y)<.24);
    const hit=stable.filter(q=>q.p.z>.27&&q.p.z<1.04).at(-1);
    if(!hit)continue;
    const leave=up.find(q=>q.t>hit.t&&q.t-hit.t<.15&&
       -side*(q.p.x-hit.p.x)>.28&&(-side*(q.p.x-hit.p.x))/(q.t-hit.t)>4.4);
    if(!leave)continue;
    const lane=Math.sign(hit.p.y);
    previousToss=floor.t;
    const atBall=events.find(e=>e.type==='floor'&&e.t>=leave.t+.16&&e.t<=leave.t+1.50&&e.side===-side);
    if(!atBall){
      out.push({side,lane,t:leave.t,readyAt:leave.t,prep:floor.t,kind:'blank',detail:'не подтверждён первый отскок после подачи'});
      continue;
    }
    const aFirst=r.findIndex((q,i)=>i>floor.index&&q.t>leave.t&&q.t<=atBall.t&&Math.sign(q.p.x)===-side);
    const inbound=aFirst>=0?r.slice(aFirst,atBall.index+1):[];
    const firstReliable=inbound.length>=4&&inbound[0].p.z>=.18&&inbound.every((q,i)=>
      Math.sign(q.p.x)===-side&&(!i||q.t-inbound[i-1].t<=Math.max(.055,2.1*interval))&&
      (q.t>=atBall.t-.07||q.p.z>.14));
    if(!firstReliable){
      out.push({side,lane,t:atBall.t,readyAt:atBall.at,prep:floor.t,kind:'blank',detail:'трек прервался до первого отскока у принимающего; следующий отскок не заменяет первый'});
      continue;
    }
    const landing=r[atBall.index].p;
    const bad=(lane*landing.y>.075||Math.abs(landing.x)>7.04||Math.abs(landing.y)>5.08);
    const edge=(Math.abs(landing.y)<=.075||Math.abs(Math.abs(landing.x)-6.95)<=.09||Math.abs(Math.abs(landing.y)-5)<=.08);
    const before=r.filter(q=>q.t>=leave.t&&q.t<atBall.t&&Math.sign(q.p.x)===side&&Math.abs(q.p.x)<2.25).at(-1);
    const after=r.find(q=>before&&q.t>before.t&&q.t<atBall.t&&Math.sign(q.p.x)===-side&&Math.abs(q.p.x)<2.25);
    // A wide seam gap or ambiguous tape/line is never used to award a point.
    let zNet=null, netClass='unseen';
    if(before&&after&&after.t-before.t<=Math.max(.16,3*interval)){
      const w=-before.p.x/(after.p.x-before.p.x), y=lerp(before.p.y,after.p.y,w);
      zNet=lerp(before.p.z,after.p.z,w)+.5*G*(after.t-before.t)**2*w*(1-w);
      const top=TAPE+.04*Math.min(1,Math.abs(y)/5);
      if(zNet>top+R+.09)netClass='clear';
      if(Math.abs(zNet-(top+R))<.095){
        const l=r.filter(q=>q.t<before.t&&before.t-q.t<.13&&Math.sign(q.p.x)===side).at(-1);
        const h=r.find(q=>q.t>after.t&&q.t-after.t<.13&&q.t<atBall.t&&Math.sign(q.p.x)===-side);
        if(l&&h){
          const incoming=(-side*(before.p.x-l.p.x))/(before.t-l.t);
          const outgoing=(-side*(h.p.x-after.p.x))/(h.t-after.t);
          if(incoming>6&&outgoing>0&&outgoing<.54*incoming)netClass='contact';
        }
      }
    }
    // Before granting a live state, check the narrow cases we can substantiate:
    // near the side/boundary or missing the finish of a legal serve => review.
    // Wide-clear centre placement followed by observed return or second bounce.
    const nextFloor=events.find(e=>e.type==='floor'&&e.side===-side&&e.t>atBall.t+.17&&e.t<atBall.t+1.40);
    const confirmedWindowEnd=nextFloor?.at??null;
    const safeReceivingZone=confirmedWindowEnd!==null&&
      r.filter(q=>q.t>=atBall.t&&q.t<=confirmedWindowEnd).every(q=>Math.abs(q.p.y)<4.2&&Math.abs(q.p.x)<9.0);
    let kind='blank',detail='сетка, ограждение или граница квадрата не подтверждены';
    if(bad&&!edge){kind='fault';detail='первый отскок вне нужного квадрата';}
    else if(!edge&&netClass==='contact'&&safeReceivingZone){kind='let';detail='по геометрии похоже на касание сетки и приземление в нужном квадрате';}
    else if(!edge&&netClass==='clear'&&safeReceivingZone){kind='valid';detail='подача прошла над сеткой и попала в нужный квадрат';}
    const readyAt=(kind==='let'||kind==='valid')?confirmedWindowEnd:atBall.at;
    out.push({side,lane,t:atBall.t,readyAt,prep:floor.t,kind,detail,zNet,netClass});
  }
  return servePointState9(out);
}
