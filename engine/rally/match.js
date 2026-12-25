function createMatchEngine({players,nearTeam=0,rule="advantage",setsToWin=2}={}){
 if(!Array.isArray(players)||players.length!==4||new Set(players.map(p=>p.id)).size!==4||players.some(p=>!p.id||![0,1].includes(p.team))||players.some((p,i)=>p.team===players[(i+1)%4].team)||![0,1].includes(nearTeam)||!["advantage","golden"].includes(rule)||![1,2,3].includes(setsToWin))throw Error("Invalid alternating service order");
 // A caller changing its local roster must not reassign a live point.
 players=players.map(({id,team})=>({id,team}));
 const s={phase:"await_serve",attempt:1,serverIndex:0,points:[0,0],games:[0,0],sets:[0,0],nearTeam,sideMapConfirmed:true,pointId:1,ballId:null,last:-Infinity,serveAt:null,pointStart:null,lastPointEnd:null,lastAttemptEnd:null,verified:true,tiebreak:false,tieStart:null,winner:null,receivingSide:null,reason:null,tempo:{betweenPoints:[],betweenAttempts:[],rallies:[],serviceAttempts:[]}};
 const seen=new Map(),journal=[];
 const server=()=>players[s.serverIndex];
 const canonical=x=>Array.isArray(x)?x.map(canonical):x&&typeof x==="object"
  ?Object.fromEntries(Object.keys(x).sort().map(k=>[k,canonical(x[k])])):x;
 const validProof=p=>Array.isArray(p)&&p.length>0&&p.every(x=>typeof x==="string"&&x.trim().length>0);
 const snapshot=()=>JSON.parse(JSON.stringify({...s,server:server().id,serverTeam:server().team,serviceCourt:(s.points[0]+s.points[1])%2?"left":"right"}));
 const flip=()=>{s.nearTeam=1-s.nearTeam;s.sideMapConfirmed=false};
 const advance=()=>s.serverIndex=(s.serverIndex+1)%4;
 function award(team,t,reason){
  if(s.serveAt!==null)s.tempo.serviceAttempts.push(t-s.serveAt);
  if(s.phase==="rally"&&s.serveAt!==null)s.tempo.rallies.push(t-s.serveAt);
  s.points[team]++;journal.push({pointId:s.pointId,t,team,reason,server:server().id,attempt:s.attempt});
  const total=s.points[0]+s.points[1],lead=s.points[team]-s.points[1-team];
  if(s.tiebreak){
   if(total%6===0)flip();
   if(s.points[team]>=7&&lead>=2){s.sets[team]++;s.games=[0,0];s.points=[0,0];s.tiebreak=false;s.serverIndex=(s.tieStart+1)%4;s.tieStart=null;if(total%6!==0)flip();}
   else if(total%2===1)advance();
  }else if(s.points[team]>=4&&(lead>=2||(rule==="golden"&&total===7))){
   s.games[team]++;s.points=[0,0];advance();
   const g=s.games[0]+s.games[1],diff=s.games[team]-s.games[1-team];
   if(g%2===1)flip();
   if(s.games[team]>=6&&diff>=2){s.sets[team]++;s.games=[0,0];}
   else if(s.games[0]===6&&s.games[1]===6){s.tiebreak=true;s.tieStart=s.serverIndex;}
  }
  s.phase=s.sets[team]>=setsToWin?"finished":"await_serve";if(s.phase==="finished")s.winner=team;
  s.pointId++;s.attempt=1;s.ballId=null;s.serveAt=null;s.pointStart=null;s.receivingSide=null;s.lastPointEnd=t;s.lastAttemptEnd=null;
 }
 function review(reason){s.phase="review";s.verified=false;s.reason=reason;return snapshot()}
 return {snapshot,journal:()=>journal.map(x=>({...x})),consume(e){
  if(!e||typeof e.id!=="string"||!e.id||!Number.isFinite(e.t))throw Error("Invalid event envelope");
  const signature=JSON.stringify(canonical(e));
  if(seen.has(e.id)){if(seen.get(e.id)!==signature)return review("conflicting duplicate");return snapshot();}
  if(e.confirmed!==true)return snapshot();
  if(e.t<s.last)throw Error("Non-monotonic match event");
  if(e.t===s.last)return review("ambiguous event order");
  seen.set(e.id,signature);s.last=e.t;
  if(s.phase==="review"||s.phase==="finished")return snapshot();
  if(e.kind==="coverage_gap"||e.kind==="unresolved_end")return review(e.kind);
  if(e.kind==="side_map"){if(s.phase!=="await_serve"||e.nearTeam!==s.nearTeam)return review("unexpected side map");s.sideMapConfirmed=true;return snapshot();}
  // A delayed decision for a prior point/attempt must not become a
  // second fault just because the same physical ball is reused.
  if(e.pointId!==undefined&&e.pointId!==s.pointId)return review("unexpected point");
  if(e.attempt!==undefined&&e.attempt!==s.attempt)return review("unexpected attempt");
  if(e.kind==="serve"){
   if(s.phase!=="await_serve"||!s.sideMapConfirmed||e.playerId!==server().id||e.court!==((s.points[0]+s.points[1])%2?"left":"right")||typeof e.ballId!=="string"||!e.ballId)return review("unexpected serve");
   if(s.lastAttemptEnd!==null)s.tempo.betweenAttempts.push(e.t-s.lastAttemptEnd);
   else if(s.lastPointEnd!==null)s.tempo.betweenPoints.push(e.t-s.lastPointEnd);
   s.phase="serve";s.serveAt=e.t;s.pointStart??=e.t;s.ballId=e.ballId;s.receivingSide=server().team===s.nearTeam?1:-1;return snapshot();
  }
  if(e.kind==="serve_legal"||e.kind==="serve_fault"||e.kind==="serve_let"){
   if(s.phase!=="serve"||e.ballId!==s.ballId)return review("serve outcome without matching serve");
   if(e.kind==="serve_legal"){s.phase="rally";return snapshot();}
   if(e.kind==="serve_fault"&&s.attempt===2){award(1-server().team,e.t,"double_fault");return snapshot();}
   s.tempo.serviceAttempts.push(e.t-s.serveAt);if(e.kind==="serve_fault")s.attempt=2;
   s.phase="await_serve";s.lastAttemptEnd=e.t;s.serveAt=null;s.ballId=null;s.receivingSide=null;return snapshot();
  }
  if(e.kind==="serve_point"){
   if(s.phase!=="serve"||e.ballId!==s.ballId||!s.sideMapConfirmed||!validProof(e.proof))return review("serve point without confirmed context");
   award(server().team,e.t,"receiver_contact_before_bounce");return snapshot();
  }
  if(e.kind==="legal_return"){
   if(s.phase!=="rally"||e.ballId!==s.ballId||e.fromSide!==s.receivingSide)return review("return does not match rally");
   s.receivingSide=-s.receivingSide;return snapshot();
  }
  if(e.kind==="terminal"){
   if(s.phase!=="rally"||e.ballId!==s.ballId||!s.sideMapConfirmed||![-1,1].includes(e.winnerSide)||!validProof(e.proof))return review("terminal without confirmed context");
   if(e.reason==="failed_return"&&e.winnerSide===s.receivingSide)return review("failed return side conflict");
   award(e.winnerSide===-1?s.nearTeam:1-s.nearTeam,e.t,e.reason??"terminal");return snapshot();
  }
  return snapshot();
 }};
}
module.exports={createMatchEngine};
