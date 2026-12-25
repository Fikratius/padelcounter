'use strict';
// No raw images or winner labels. Neither recording identity nor the absolute
// clock can be proven from these historical summary reports alone.
const {windows}=require('../../engine/integration/rig-recheck');
const base='../../research/plai-cloud-dec24/extended-learning/v3/';
const full=require(base+'ten-minute-score.json');
const local=require(base+'terminal-audit.json');
const seconds=x=>Math.round(x*1000)/1000;
function inspect(main,clip){
  const plans=windows(main),fps=main.replay.fps;
  if(fps!==clip.replay.fps||plans.length<2||plans.length!==clip.rallies.length)
    throw Error('unmatched clocks');
  const rows=plans.map((window,i)=>{
    const a=main.rallies[window.index],b=clip.rallies[i];
    const offset=seconds(a.start-b.start),ticks=Math.round(offset*fps);
    const ids=new Set(a.serve.rayIds);
    const common=b.serve.rayIds.filter(id=>{
      const [tick,camera]=id.split('/');
      return ids.has((Number(tick)+ticks)+'/'+camera);
    });
    if(b.reason!=='unknown_ending'||b.winnerSide!==null||
        a.serve.side!==b.serve.side||common.length!==b.serve.rayIds.length||common.length<4)
      throw Error('unmatched serve evidence');
    const {bounce,net,wideMixedBounce}=b.physicalEndingAudit;
    const c=bounce.counts,stereo=c.validRayHistogram['2'];
    if(c.frames!==b.observed||c.stereoAccepted+c.stereoRejected+c.sigmaRejected!==stereo||
        c.frames!==stereo+c.validRayHistogram['1'])throw Error('inconsistent depth summary');
    const last=a.coverageGap.lastObservedAt,relative=b.coverageGap.lastObservedAt;
    return {id:a.id,window,offset,commonLaunchRays:common.length,primaryLaunchRays:ids.size,
      full:{start:a.start,observations:a.observed,lastBeforePause:last,pausedAt:a.coverageGap.pausedAt},
      clip:{start:b.start,observations:b.observed,lastBeforePause:relative,
        stereo,accepted:c.stereoAccepted,triangulationRejected:c.triangulationReasons,
        additionalSigmaRejects:c.sigmaRejected,bestStereoRunCappedAt7:c.maxConsecutive,
        minFramesForOneBounceWindow:7,bounceWindows:c.windows,
        wideMixedScans:wideMixedBounce.counts.scans,wideMixedBounces:wideMixedBounce.counts.bounces,
        net:net.counts},
      hypotheticalLastDifference:seconds(relative+offset-last)};
  });
  if(rows.some(r=>r.offset!==rows[0].offset))throw Error('clock offset varies');
  return {source:'archived PLAI V3 reports',sourceAndClockVerified:false,scoreEligible:false,
    sourceFramesReplayed:false,automaticMerge:false,rows};
}
module.exports={inspect};
if(require.main===module)console.log(JSON.stringify(inspect(full,local),null,2));
