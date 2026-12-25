'use strict';

// Compare against archived optical coordinates only after masking BOTH
// cameras. No outcome, anchor, projected virtual ray, XYZ or flight fit enters
// reconstruction. Association and clock are those of the existing archive.
const fs=require('node:fs');
const path=require('node:path');
const readline=require('node:readline');
const zlib=require('node:zlib');
const {cameraAdapter}=require('./camera_adapter');
const {recoverGaps,positionAt,searchCenter,sameTrack}=require('../../engine/vision/flight-gap');
const defaultArchive=path.join(__dirname,'results/padelvic-49226794704/replay');
const calibration=require('../../research/padelvic-pilot/calibration.json');
const cameras=calibration.map(({C,R,K,D})=>cameraAdapter({
  C,R,f:K[0][0],c:[K[0][2],K[1][2]],k1:D[0],k2:D[1]
}));
const rounded=x=>Number(x.toFixed(4));
const distance=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);

function continuity(rows,checkIDs=false) {
  let previous;
  const runs=[];
  for (const p of rows) {
    if (previous && p.frame<=previous.frame) throw Error('duplicate or unordered frame');
    if (!previous || p.frame!==previous.frame+1 || (checkIDs && !sameTrack(previous,p))) runs.push(0);
    runs[runs.length-1]++;
    previous=p;
  }
  const atLeast=n=>runs.filter(x=>x>=n).reduce((s,x)=>s+x,0);
  return {frames:rows.length,runs:runs.length,longestFrames:Math.max(0,...runs),
    framesInRunsAtLeast10:atLeast(10),framesInRunsAtLeast20:atLeast(20)};
}

function errors(values) {
  const sorted=[...values].sort((a,b)=>a-b);
  const quantile=q=>sorted.length ? rounded(sorted[Math.ceil(sorted.length*q)-1]) : null;
  return {count:sorted.length,medianPx:quantile(.5),p90Px:quantile(.9),
    within3Px:sorted.filter(d=>d<=3).length,over5Px:sorted.filter(d=>d>5).length};
}

// Linear interpolation of each camera's own endpoint pixels, using its
// original exposure times. Do not pretend the GoPro was sampled at 50 Hz.
function linear(left,right,test,view) {
  const at=p=>p.t+(view==='b'?p.dt:0);
  const alpha=(at(test)-at(left))/(at(right)-at(left));
  return left[view].map((x,i)=>x+alpha*(right[view][i]-x));
}

function maskedTest(pairs,length,rig) {
  // One central block per uninterrupted run. In each trial all masked
  // pixels are removed together, including all their derived metadata.
  const hidden=new Map(), visible=[];
  for (let i=0;i<pairs.length;) {
    let end=i+1;
    while (end<pairs.length && pairs[end].frame===pairs[end-1].frame+1) end++;
    const first=i+Math.floor((end-i-length)/2);
    for (let j=i;j<end;j++) {
      const p=pairs[j];
      if (end-i>=length+2 && j>=first && j<first+length) hidden.set(p.frame,p);
      else visible.push(p);
    }
    i=end;
  }
  const {bridges}=recoverGaps(visible,rig);
  const kept=new Map(visible.map(p=>[p.frame,p]));
  const baseline=[],flight=[],corrected=[];
  for (const bridge of bridges) {
    const first=bridge.estimates[0].frame;
    if (!hidden.has(first)) continue;
    if (bridge.estimates.length!==length) throw Error('unexpected mask');
    const a=kept.get(first-1),b=kept.get(first+length);
    for (const {frame} of bridge.estimates) {
      const test=hidden.get(frame);
      // Only now access each original target time and withheld pixels.
      const views=['a','b'];
      baseline.push(Math.max(...views.map(v=>distance(linear(a,b,test,v),test[v]))));
      corrected.push(Math.max(...views.map((v,i)=>{
        const t=test.t+(i?test.dt:0);
        return distance(searchCenter(bridge,rig,i,t).pixel,test[v]);
      })));
      flight.push(Math.max(...views.map((v,i)=>{
        const t=test.t+(i?test.dt:0);
        return distance(rig[i].project(positionAt(bridge.flight,t)),test[v]);
      })));
    }
  }
  return {gapFrames:length,maskedFrames:hidden.size,estimatedFrames:flight.length,
    linearPixels:errors(baseline),gravityRays:errors(flight),correctedProjection:errors(corrected)};
}

function createGapAudit() {
  const pairs=[];
  let frames=0;
  function push(row) {
    if (row.frame!==frames || !Number.isFinite(row.t) || Math.abs(row.t-frames/50)>1e-6)
      throw Error('expected contiguous 50 Hz PadelVic source');
    frames++;
    const mode=row.modes?.['rate-aware'];
    if (mode?.sourceAlternatives?.length || mode?.observations?.length)
      throw Error('expected source-only single-hypothesis replay');
    const source=mode?.source;
    if (source===null) return;
    const p=source?.p;
    if (!p || p.frame!==row.frame || p.source!=='two_source_rays')
      throw Error('incompatible PadelVic source pair');
    // full_neural_fusion.py reuses local track names after every 100 ticks.
    pairs.push({frame:p.frame,t:row.t,batch:Math.floor(p.frame/100),source:p.source,
      trackA:p.monoA,trackB:p.monoB,frameB:p.gopro_frame,dt:p.clockResidual,
      readyAt:p.readyAt,a:p.a,b:p.b,ambiguous:p.ambiguous});
  }
  function report(expectedFrames,onBridges) {
    if (frames!==expectedFrames) throw Error('incomplete replay');
    const {bridges,rejections}=recoverGaps(pairs,cameras);
    if (onBridges) onBridges(bridges);
    const added=bridges.flatMap(b=>b.estimates);
    const combined=pairs.concat(added).sort((a,b)=>a.frame-b.frame);
    return {schema:'padelvic-flight-gap-v1',frames,fps:50,scoreEligible:false,
      independentGroundTruth:false,identityCertified:false,clockCertified:false,
      observedOnly:continuity(pairs),observedAndEstimated:continuity(combined),
      sameLocalTracks:{observedOnly:continuity(pairs,true),observedAndEstimated:continuity(combined,true)},
      estimates:added.length,bridges:bridges.length,rejections,
      maximumAvailabilityLagSeconds:rounded(added.reduce((v,p)=>Math.max(v,p.readyAt-p.t),0)),
      masked:[1,2,3].map(length=>maskedTest(pairs,length,cameras)),
      limitations:[
        'Offline estimates only. No additional optical observations, verified contacts or awarded points.',
        'Masks test recovery after archival selection and association, not detector recall or same-ball identity.',
        'Each mask length is a separate trial on the same recording. Errors use the worse camera on accepted frames only.'
      ]};
  }
  return {push,report};
}

async function run(archive=defaultArchive,destination) {
  const manifest=JSON.parse(fs.readFileSync(path.join(archive,'source-manifest.json'),'utf8'));
  const records=fs.createReadStream(path.join(archive,'source-and-virtual.jsonl.gz'));
  const stream=records.pipe(zlib.createGunzip());
  records.on('error',e=>stream.destroy(e));
  const audit=createGapAudit();
  for await (const line of readline.createInterface({input:stream,crlfDelay:Infinity}))
    audit.push(JSON.parse(line));
  return audit.report(manifest.frames,destination ? bridges=>{
    const output={schema:'padelvic-estimated-gaps-v1',scoreEligible:false,observed:false,bridges};
    fs.writeFileSync(destination,JSON.stringify(output)+'\n',{flag:'wx'});
  } : undefined);
}
module.exports={createGapAudit,run,maskedTest};
if (require.main===module) run(process.argv[2],process.argv[3])
  .then(result=>console.log(JSON.stringify(result,null,2)))
  .catch(e=>{console.error(e);process.exitCode=1;});
