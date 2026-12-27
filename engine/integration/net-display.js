'use strict';
const {createOpticalSession}=require('./optical-session');

// Each message replaces the whole display. A receiver can ignore seq values
// it has seen for this match and clock. Teams stay in A/B order across ends.
function createNetDisplay(header,publish){
  if(typeof publish!=='function')throw Error('Missing display sink');
  const session=createOpticalSession(header);
  let seq=0,previous=null;
  function emit(published){
    const {matchId,clockId,board:b,channel,coordinateSystem,provisionalFinished}=session.snapshot();
    const {status,reason,stale,nearTeam,pointCount,pendingIds,sets,games,displayPoints,setScores,tiebreak}=b;
    const key=JSON.stringify([status,reason,nearTeam,pointCount,pendingIds]);
    if(key===previous?.key)return;
    // A changed side map or pending review must never repeat the last award.
    const point=pointCount>(previous?.pointCount??0)?b.pointResults.at(-1):null;
    const kind=point?'point':previous?'status':'start';
    previous={key,pointCount};
    publish({schema:'swoosh-net-display-v1',matchId,clockId,seq:++seq,published,kind,
      channel,coordinateSystem,scoreEligible:false,scoreCertified:false,provisionalFinished,
      status,reason,stale,nearTeam,pointCount,pendingIds,sets,games,displayPoints,setScores,tiebreak,
      pointId:point?.id??null,ballId:point?.ballId??null,t:point?.t??null,
      team:point?.team??null,winnerSide:point?.winnerSide??null,pointReason:point?.reason??null});
  }
  function push(frame){
    const update=session.push(frame);
    // Only an automatic decision or a player observation can change the board.
    if(update.autoEstimate||frame.players)emit(update.readyAt);
    return update;
  }
  emit(header.start);
  return {push,snapshot:session.snapshot,finish:session.finish};
}
module.exports={createNetDisplay};
