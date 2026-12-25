'use strict';
const {createPlayerIdentity} = require('../vision/player-identity');

// The association module has no access to the score. Its initial anonymous
// near pair is linked to the team selected at START, once, before point one.
// A rule change merely opens an eligibility window. It cannot move a pair.
function createEndObserver(initialNear) {
  const identity = createPlayerIdentity();
  const recentIds=new Map();
  function uniqueSamples(ps,at) {
    for (const [id,t] of recentIds) if(at-t>3)recentIds.delete(id);
    for (const k of ['observationId','id','trackletId']) {
      const ids = ps.map(q=>q[k]).filter(v=>v!=null);
      if(new Set(ids).size!==ids.length)return false;
      if(k==='observationId'){
        if(ids.some(id=>recentIds.has(id)))return false;
        for(const id of ids)recentIds.set(id,at);
      }
    }
    // Do not bootstrap players from location alone or duplicate descriptors.
    return new Set(ps.map(q=>JSON.stringify(q.appearance))).size===4;
  }
  let last = -Infinity, bound = false, sample = null, changes = 0;
  const clear = () => { sample = null; };
  function observe(p, t, asOf, state) {
    if (!Number.isFinite(t)||!Number.isFinite(asOf)||asOf<t||![0, 1].includes(initialNear) || !Number.isFinite(p?.t) || p.t <= last ||
        p.t > t || t - p.t > .35 || !Number.isFinite(p.readyAt) ||
        p.readyAt < p.t || p.readyAt > asOf || !state.started || state.reason || state.finished) return;
    if (!bound && state.prior) return; // No retrospective identity assignment.
    const fresh = !p.interpolated && !p.predicted && p.observed!==false && Array.isArray(p.players) && p.players.length === 4 &&
      p.players.every(q => q?.observed === true && !q.predicted && !q.interpolated &&
        Array.isArray(q.xy) && Math.abs(q.xy[1]-10) >= 1) && uniqueSamples(p.players,p.t);
    const r = identity.step({t:p.t, players:fresh ? p.players : []});
    if (p.t-last > .4) clear();
    last = p.t;
    if (!fresh || r.nearTeam == null || (state.prior && p.t <= state.prior.readyAt)) {
      clear();
      return;
    }
    const team = r.nearTeam === 0 ? initialNear : 1-initialNear;
    if (team !== sample?.team) sample = {team, start:p.t, n:0};
    sample.n++;
    if (sample.n < 3 || p.t - sample.start < .35 - 1e-8) return;
    if (!bound) {
      if (team === initialNear) bound = true;
      return;
    }
    if (state.nearTeam !== null) {
      if (team !== state.nearTeam) return {conflict:true};
      return;
    }
    const a = state.prior;
    if (!a || sample.start <= a.readyAt || team !== (a.winnerSide === -1 ? 1-a.team : a.team)) return;
    const e = {kind:'side_map', id:'observed-ends:'+a.id, nearTeam:team, t:p.t,
      readyAt:asOf, source:'player_appearance', confirmed:false, scoreEligible:false,
      firstSample:sample.start, samples:sample.n, afterPoint:a.id};
    changes++;
    clear();
    return e;
  }
  return {observe, report:()=>({bound, changes, identity:identity.report()})};
}
module.exports={createEndObserver};
