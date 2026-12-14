/* Observation-only sequential reconstruction. Reference is NOT input to fit. */
const A=require("./anatomy-lab.js"),B=require("./human-benchmark.js"),E=require("./evaluate-reference.js"),fs=require("node:fs");
function run(input){
 E.validate(input);
 const previous=new Map(),outputs=[];let total=0,covered=0,observed=0,temporalOnly=0,errors=[],commonRaw=[],commonAnatomy=[];
 for(const sample of input.samples){
  const last=previous.get(sample.playerId);
  const old=last&&sample.t-last.t<=.12?last.fit:null;
  // Floor assumption requires explicit independent label; unknown is not grounded.
  const fit=A.fit(sample.observations,old,{grounded:sample.grounded===true,scale:input.subjectScale?.[sample.playerId]??1});
  if(fit.status==="experimental")previous.set(sample.playerId,{t:sample.t,fit});else previous.delete(sample.playerId);
  for(const [j,ref] of Object.entries(sample.reference)){total++;const p=fit.joints[j];if(!p)continue;covered++;if(p.views===0)temporalOnly++;else observed++;
   const error=Math.hypot(...p.xyz.map((x,i)=>x-ref[i]));errors.push(error);
   const raw=B.reconstruct(sample.observations[j]||[]);if(raw){commonRaw.push(Math.hypot(...raw.xyz.map((x,i)=>x-ref[i])));commonAnatomy.push(error)}
  }
  outputs.push({t:sample.t,playerId:sample.playerId,fit,coachingAllowed:false});
 }
 const mean=a=>a.length?a.reduce((s,x)=>s+x,0)/a.length:null;
 return {schema:"shadow-anatomy-evaluation/0.1",captureMode:input.captureMode,matchId:input.matchId,clockId:input.clockId,calibrationId:input.calibrationId,geometry:"nominal-2+2-only",metrics:{coverage:total?covered/total:null,mpjpeM:mean(errors),commonStereoCount:commonRaw.length,commonStereoRawM:mean(commonRaw),commonStereoAnatomyM:mean(commonAnatomy),observedJointCount:observed,temporalOnlyCount:temporalOnly},coachingAllowed:false,warning:"Independent reference declared by input. Nominal calibration only, no verified metric or visual fidelity.",outputs};
}
module.exports={run};
if(require.main===module){if(!process.argv[2])throw Error("Usage: node evaluate-anatomy.js reference.json");console.log(JSON.stringify(run(JSON.parse(fs.readFileSync(process.argv[2],"utf8"))),null,2))}
