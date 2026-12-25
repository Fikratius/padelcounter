'use strict';
// Offline WPT diagnostic only. A clip boundary is a processing timestamp,
// never a measured terminal contact. The score starts at an assumed 0–0.
const {createEstimatedScoreboard}=require('./basic-scoreboard');
const {isDeepStrictEqual:equal}=require('node:util');
const team=x=>x===0||x===1;
const sha=x=>typeof x==='string'&&/^[0-9a-f]{64}$/.test(x);

function replayWpt(input){
  if(input?.schema!=='wpt-video-estimates-v1'||input.estimated!==true||
     input.scoreEligible!==false||input.productionEligible!==false||
     !sha(input.videoSha256)||!sha(input.detectorSha256)||!sha(input.sideSha256)||
     !Number.isSafeInteger(input.frames)||input.frames<1||!Number.isFinite(input.fps)||
     input.fps<=0||!Array.isArray(input.clips))throw Error('invalid experimental WPT file');
  const {fps,frames,clips}=input;
  const board=createEstimatedScoreboard({started:true,nearTeam:null,rule:'golden'});
  const seen=new Map(),states=[];
  let blockedBy=null,last=0,skipped=0,duplicates=0;
  const block=(index,start,end,reason)=>{
    blockedBy={index,start,end,reason};
    board.freeze(reason);
  };
  for(const [index,row] of clips.entries()){
    if(!row||!Number.isSafeInteger(row.start)||!Number.isSafeInteger(row.end)||
       row.start<0||row.end<=row.start||row.end>frames)throw Error('invalid WPT frame bounds');
    const {start,end,winner,nearTeam}=row;
    const id='wpt/'+input.videoSha256+'/'+start+'-'+end;
    if(seen.has(id)){
      if(!equal(seen.get(id),row)){block(index,start,end,'conflicting_duplicate');break;}
      duplicates++;
      continue;
    }
    if(start!==last){block(index,Math.min(start,last),Math.max(start,last),
      start<last?'overlap_or_out_of_order':'coverage_gap');break;}
    seen.set(id,row);
    last=end;
    if(row.skip===true){skipped++;continue;}
    if(row.scoreEligible!==false||row.confirmed===true||row.productionEligible===true)
      throw Error('expected an unverified clip');
    // Nearly identical setups across the edit could be a second serve
    // or hidden play. A clip-level estimate cannot repair the missing history.
    if(input.method==='no-ad-reconstruction' && row.repeatSimilarity>.85){
      block(index,start,end,'ambiguous_restart');break;
    }
    const reason=!team(nearTeam)?'missing_near_team':!team(winner)?'missing_winner':
      (!Number.isSafeInteger(row.observed)||row.observed<1)?'missing_observations':null;
    if(reason){block(index,start,end,reason);break;}
    const before=board.snapshot(),t=end/fps;
    if(before.status==='finished'){block(index,start,end,'event_after_match_end');break;}
    if(before.nearTeam===null){
      // This is a setup assumption based on the inferred uniform colour.
      // Keep this event before the estimate but available only at clip end.
      const mapped=board.submitSideMap({id:id+'/map',t:(end-.5)/fps,readyAt:t,nearTeam});
      if(mapped.stale){block(index,start,end,mapped.reason);break;}
    }else if(before.nearTeam!==nearTeam){
      block(index,start,end,'unexpected_near_team');break;
    }
    const state=board.submitEstimate({id:id+'/estimate',ballId:id,t,readyAt:t,
      winnerSide:winner===nearTeam?-1:1,reason:'wpt_video_estimate',
      proof:[id,'detector/'+input.detectorSha256,'side/'+input.sideSha256]});
    if(state.pointCount!==before.pointCount+1){
      block(index,start,end,state.reason??'unresolved_point');break;
    }
    states.push({index,start,end,nearTeam,winner,points:state.displayPoints,games:state.games,
      sets:state.sets,tiebreak:state.tiebreak});
  }
  if(!blockedBy&&last<frames)block(clips.length,last,frames,'unsegmented_tail');
  const {status,stale,pointCount,displayPoints,games,sets}=board.snapshot();
  return {schema:'wpt-estimated-score-v1',videoSha256:input.videoSha256,estimated:true,
    confirmed:false,productionEligible:false,scoreEligible:false,
    assumptions:{zeroStart:true,rule:'golden',teamMap:'clip_nearTeam'},
    status,stale,blockedBy,skipped,duplicates,pointCount,displayPoints,games,sets,states};
}
module.exports={replayWpt};
if(require.main===module){
  if(process.argv.length!==3)throw Error('expected predictions.json');
  const data=require('node:fs').readFileSync(process.argv[2]);
  console.log(JSON.stringify(replayWpt(JSON.parse(data)),null,2));
}
