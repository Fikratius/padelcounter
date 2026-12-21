'use strict';
// Candidate service windows from observed stereo departures. Neither the
// contact, the diagonal bounce nor a fault is certified by this detector.
const median = xs => xs.slice().sort((a,b) => a-b)[Math.floor(xs.length/2)];
const mean = xs => xs.reduce((sum,x) => sum+x,0)/xs.length;
const round = x => Math.round(x*1000)/1000;

function line(times, values) {
  const t = mean(times), value = mean(values);
  const slope = mean(times.map((s,i) => (s-t)*(values[i]-value))) /
    mean(times.map(s => (s-t)**2));
  const at = s => value + slope*(s-t);
  const error = times.map((s,i) => Math.abs(at(s)-values[i]));
  return {slope,at,peak:Math.max(...error),mad:median(error)};
}

function departure(path) {
  const first = path[0], last = path.at(-1);
  if (path.length<5 || last.t-first.t<.099 || first.d-last.d<2.4 ||
      path.some((p,i) => i && p.t-path[i-1].t>.18)) return null;
  const times = path.map(p => p.t-first.t);
  const depth = line(times,path.map(p => p.d));
  const lateral = line(times,path.map(p => p.d*Math.tan(p.h)));
  const speed = -depth.slope;
  if (!(speed>=6 && speed<=35 && depth.mad<=.3 && depth.peak<=.9 &&
        lateral.mad<=.22 && lateral.peak<=.65)) return null;
  // Recover the serving flank from a short backward projection if the
  // beginning of the flight was hidden. Keep only the actual rays as proof.
  const atDepth = d => (depth.at(0)-d)/speed;
  const x = lateral.at(atDepth(8));
  const target = lateral.at(atDepth(-5));
  // A wide first attempt can still be followed by a second serve. Require
  // the projected crossing to be on court, not a legal predicted landing.
  if (atDepth(8)<-.35 || Math.abs(x)>5.3 || Math.abs(x)<.3 ||
      Math.sign(x)*target>.65 || Math.abs(lateral.at(atDepth(0)))>5) return null;
  return {speed, x, target};
}

function formation(poses, start, end, side, x) {
  // The server can be clipped at the rear edge until just before departure.
  // Check the partner and receivers over a longer interval, and require
  // independent observations of the server around the flight.
  const positions = [], front = [];
  let total = 0;
  for (const pose of poses) {
    if (pose.t<start-1.6) continue;
    if (pose.t>end) break;
    total++;
    const own = pose.feet.filter(f => f.side===side);
    const other = pose.feet.filter(f => f.side===-side);
    const partner = own.filter(f => f.d<5.8);
    if (partner.length!==1 || other.length!==2 || other.some(f => f.d<5.7)) continue;
    front.push(partner[0].x);
    const server = own.find(f => f.d>=6.8);
    if (server && pose.t>=start-1) positions.push(server.x);
  }
  if (front.length<3 || front.length<total*.5 || positions.length<2) return null;
  const serverX = median(positions), partnerX = median(front);
  if (Math.abs(serverX)<.35 || x*serverX<=0 || Math.abs(x-serverX)>2.1 ||
      median(positions.map(v => Math.abs(v-serverX)))>.6 ||
      median(front.map(v => Math.abs(v-partnerX)))>.65) return null;
  return {serverX:round(serverX),formationFrames:front.length,serverFrames:positions.length};
}

function serveWindows(ball, poses, trace=null) {
  const starts = [];
  let skipUntil = -Infinity;
  for (let i=0; i<ball.length; i++) {
    const p = ball[i];
    if (p.t<skipUntil || !(p.d>0 && p.d<=4.5)) continue;
    const path = [];
    for (let j=i; j>=0 && p.t-ball[j].t<=.65; j--) {
      const q = ball[j];
      if (q.side!==p.side) break;
      if (q.d>0 && q.d<11 && Number.isFinite(q.h)) path.unshift(q);
    }
    // Test suffixes in case a preparation bounce or a stray detection
    // precedes a clean outgoing track. Lock once detected for prefix replay.
    while (path.length>=5) {
      const fit = departure(path);
      if (!fit) { path.shift(); continue; }
      const start = path[0].t, side = p.side;
      const players = formation(poses,start,p.t,side,fit.x);
      if (trace) trace.push({start,side,end:p.t,stage:players?'accepted':'formation',
        speed:round(fit.speed),originX:round(fit.x),targetX:round(fit.target)});
      if (!players) { path.shift(); continue; }
      const attempt = {start,side,...players,rayIds:path.flatMap(q=>q.ids),
        observedUntil:p.t,closingSpeed:round(fit.speed),projectedX:round(fit.x)};
      const previous = starts.at(-1);
      // Repeated service from the same box after a short reset is one
      // proposed rally. Do not merge if an intervening return was tracked.
      let attempts = [];
      if (previous && previous.side===side && previous.serverX*players.serverX>0 &&
          start-previous.start<=14) {
        const between = ball.filter(q=>q.t>previous.observedUntil+.8 && q.t<start-.7);
        const exchange = between.filter(q=>q.side!==side).length>=4 ||
          between.some(q=>q.side===side && q.d>0 && q.d<4);
        if (!exchange) attempts = starts.pop().attempts;
      }
      starts.push({...attempt,attempts:[...attempts,attempt]});
      skipUntil = p.t+1;
      break;
    }
  }
  return starts;
}

module.exports = {serveWindows};
