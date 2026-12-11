/* Hybrid net-end detector: estimate the ball's approach in stereo,
   then require a positive drop on the same side in a continuing camera.
   It consumes observations only; no external match annotation can award a point. */
function netEndFromObservations(frames, cameras, rebuilt) {
  const netSurface = y => TAPE + .04 * Math.min(1, Math.abs(y)/5);
  function fit(items, key, gravity = 0) {
    const n=items.length, base=items.at(-1).t;
    let st=0,stt=0,sv=0,stv=0;
    for(const a of items){
      const t=a.t-base, v=a.p[key]+.5*gravity*t*t;
      st+=t; stt+=t*t; sv+=v; stv+=t*v;
    }
    const den=n*stt-st*st;
    if(den<=1e-8)return null;
    const speed=(n*stv-st*sv)/den, intercept=(sv-speed*st)/n;
    const value=t=>intercept+t*speed-.5*gravity*t*t;
    const err=Math.sqrt(items.reduce((s,a)=>s+(value(a.t-base)-a.p[key])**2,0)/n);
    return {speed,err,value};
  }
  // With no visible return exchange, a net event could be a service fault or let.
  // Three alternating, sustained tracked flight fragments are a conservative
  // open-rally guard for this offline single-point window, not a serve detector.
  function openPlayBefore(t) {
    const groups=[];
    for (const a of rebuilt) {
      if (a.t>t-.15) break;
      if(Math.abs(a.p.x)<1.5||a.p.z<.24)continue;
      const side=Math.sign(a.p.x), last=groups.at(-1);
      if(!last||side!==last.side||a.t-last.last>.33)groups.push({side,first:a.t,last:a.t,rows:[a]});
      else {last.rows.push(a); last.last=a.t;}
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
  let best=null, phaseBlocked=false;
  for(let i=2;i<rebuilt.length;i++){
    const last=rebuilt[i], side=Math.sign(last.p.x), ax=Math.abs(last.p.x);
    if(ax<.23||ax>1.45||last.p.z<.25||last.p.z>1.25)continue;
    const lead=rebuilt.slice(Math.max(0,i-18),i+1).filter(x=>last.t-x.t<=.182);
    if(lead.length<3||last.t-lead[0].t<.065||lead.some(x=>Math.sign(x.p.x)!==side))continue;
    const fx=fit(lead,'x'),fy=fit(lead,'y'),fz=fit(lead,'z',G);
    if(!fx||!fy||!fz||-side*fx.speed<5||-side*fx.speed>33||Math.abs(fy.speed)>10||
       fx.err>.19||fy.err>.14||fz.err>.13)continue;
    const dt=(side*(R+.015)-fx.value(0))/fx.speed;
    if(dt<.012||dt>.154)continue;
    const tHit=last.t+dt,Y=fy.value(dt),Z=fz.value(dt);
    if(Math.abs(Y)>4.65||Z<R+.09||Z>netSurface(Y)+R-.012)continue;
    const next=frames.filter(f=>f.t>=tHit-.037&&f.t<=tHit+.135&&f.t>last.t+eps);
    for(const c of cameras){
      if(Math.sign(c.forward.x)!==side)continue;
      const track=[];
      for(const f of next){
        const hits=f.observations.filter(o=>o.id===c.id);
        if(hits.length!==1)continue;
        const o=hits[0],d=normaliseObservation(c,o);
        if(d.x*side<=.2)continue;
        const near=add(c.position,mul(d,.045/dot(d,c.forward)));
        // At some plausible same-side depth near the tape, the ray must stay
        // close to the approaching ball's projected lateral position.
        const lateralOK=[.1,.2,.3,.45,.6,.85].some(a=>{
          const k=(side*a-c.position.x)/d.x;
          if(k<=0)return false;
          const q=add(c.position,mul(d,k));
          return Math.abs(q.y-Y)<.24&&q.z>R&&q.z<netSurface(Y)+.13;
        });
        if(lateralOK)track.push({t:f.t,u:o.u/W,v:o.v/H,near,d});
      }
      if(track.length<3)continue;
      const a=track[0], b=track.at(-1);
      if(b.t-a.t<.047||b.t-tHit<.038||b.t-tHit>.135||
         a.v>.53||b.v<.72||b.v-a.v<.19||b.d.z>-.2||
         side*b.near.x < -R+.005||b.near.z+R>netSurface(Y)-.062)continue;
      let monotone=true;
      for(let j=1;j<track.length;j++)
        if(track[j].v<track[j-1].v-.035||track[j].t-track[j-1].t>.085)monotone=false;
      if(!monotone||Math.max(...track.map(x=>x.u))-Math.min(...track.map(x=>x.u))>.31)continue;
    // Opposite-half stereo after the proposed contact vetoes a loss.
    if(rebuilt.slice(i+1).some(x=>x.t<=b.t&&x.t>=tHit-.018&&
         (-side*x.p.x)>.12&&x.p.z>R))continue;
    // A significant far-side mono signal also vetoes; don't use absence as proof.
    if(frames.some(f=>f.t>tHit+.015&&f.t<=b.t&&f.observations.some(o=>{
      const c=cameras.find(c=>c.id===o.id);
      if(!c||Math.sign(c.forward.x)===side)return false;
      const d=normaliseObservation(c,o);
      if(Math.sign(d.x)!==-side||Math.abs(d.x)<.12)return false;
      const p=add(c.position,mul(d,(-side*.65-c.position.x)/d.x));
      return Math.abs(p.y)<5&&p.z>=R&&p.z<4;
    })))continue;
      if(!openPlayBefore(lead[0].t)){phaseBlocked=true;continue;}
      const cand={winnerSide:-side,t:tHit,readyAt:b.t,reason:'Мяч дошёл до сетки и упал на стороне ударившего',method:'Стерео на подлёте, одна камера на падении',camera:c.id,monoFrames:track.length,approachFrames:lead.length,kind:'net',approachZ:Z};
      if(!best||cand.readyAt<best.readyAt)best=cand;
    }
  }
  return {decision:best,phaseBlocked};
}
