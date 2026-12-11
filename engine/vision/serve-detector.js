// Context detector: independent of exact 3D ball continuity and match score.
// Input signals must originate from observed players/ball, not expected score.
function detectServeAttempts(samples,{maxGap=1.5,minPause=.7}={}){
 const out=[];let last=-Infinity,prep=null,pauseSince=null,active=false;
 for(const s of samples){
  if(!Number.isFinite(s.t)||s.t<=last)throw Error("Non-monotonic serve samples");
  if(s.t-last>maxGap){prep=null;pauseSince=null;active=false;}last=s.t;
  if(s.rallyActive===false){pauseSince??=s.t;active=false;}
  if(s.rallyActive===true&&!prep){pauseSince=null;active=true;}
  if(prep&&s.t-prep.t>maxGap)prep=null;
  if(!active&&s.behindServiceLine===true&&s.receiverDiagonal===true&&s.underhandPrep===true&&[-1,1].includes(s.side)&&pauseSince!==null&&s.t-pauseSince>=minPause){
   if(!prep||prep.side!==s.side)prep={t:s.t,side:s.side,playerId:s.playerId??null};
  }
  if(prep&&s.side===prep.side&&(!prep.playerId||!s.playerId||prep.playerId===s.playerId)&&(s.racketContact===true||s.ballDeparture===true)){
   out.push({kind:"serve_candidate",t:s.t,readyAt:s.t,side:prep.side,playerId:prep.playerId,prep:prep.t,detail:"context-supported attempt; legality unknown"});
   prep=null;pauseSince=null;active=true;
  }
 }
 return out;
}
if(typeof module!=="undefined"&&module.exports)module.exports={detectServeAttempts};
