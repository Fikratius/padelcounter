'use strict';
// Appearance-based association for four observed players; roster initialized
// from visible starting halves, no point winners or game rules used.
// Descriptors must come from an external player detector, not guessed IDs.
function createTeamAssociation(initial,{maxDistance=.25,minMargin=.08}={}){
 const valid=p=>Array.isArray(p?.appearance)&&p.appearance.length>0&&p.appearance.every(Number.isFinite)&&[-1,1].includes(p.side);
 if(!Array.isArray(initial)||initial.length!==4||!initial.every(valid)||initial.filter(p=>p.side===-1).length!==2||new Set(initial.map(p=>p.appearance.length)).size!==1)throw Error('need four visible initial players');
 const roster=initial.map((p,id)=>({id,team:p.side===-1?0:1,appearance:p.appearance.slice()}));
 const permutations=(xs)=>xs.length?xs.flatMap(x=>permutations(xs.filter(y=>y!==x)).map(p=>[x,...p])):[[]];
 const distance=(a,b)=>Math.sqrt(a.reduce((s,x,i)=>s+(x-b[i])**2,0));
 return {associate(observations){
  if(!Array.isArray(observations)||observations.length!==4||!observations.every(p=>valid(p)&&p.appearance.length===roster[0].appearance.length))return {status:'review',nearTeam:null,reason:'incomplete_players'};
  const ranked=permutations([0,1,2,3]).map(p=>({p,d:p.map((j,i)=>distance(roster[i].appearance,observations[j].appearance))})).map(x=>({...x,cost:x.d.reduce((s,d)=>s+d,0)})).sort((a,b)=>a.cost-b.cost);
  const a=ranked[0];
  if(a.d.some(d=>d>maxDistance)||ranked[1].cost-a.cost<minMargin)return {status:'review',nearTeam:null,reason:'ambiguous_identity'};
  const near=roster.filter((p,i)=>observations[a.p[i]].side===-1).map(p=>p.team);
  if(near.length!==2||near[0]!==near[1])return {status:'review',nearTeam:null,reason:'teams_crossing_or_mixed'};
  return {status:'observed_mapping',nearTeam:near[0],players:roster.map((p,i)=>({id:p.id,team:p.team,side:observations[a.p[i]].side}))};
 }};
}
module.exports={createTeamAssociation};
