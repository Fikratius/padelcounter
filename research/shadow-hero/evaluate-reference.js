/* External reference validation: input must contain independently obtained
   court-space joints and actual SWOOSH-space 2D observations. No projection
   of reference points into observations in this path. */
const B=require("./human-benchmark.js"),fs=require("node:fs");
function validate(x){
 if(x.schema!=="shadow-evaluation/0.1"||!["physical","virtual-image"].includes(x.captureMode)||typeof x.matchId!=="string"||!x.matchId.trim()||typeof x.clockId!=="string"||!x.clockId.trim()||typeof x.calibrationId!=="string"||!x.calibrationId.trim()||x.referenceIndependent!==true||!Array.isArray(x.samples)||!x.samples.length)throw Error("Invalid evaluation manifest");
 const cams=B.cameras(),ids=new Set(cams.map(c=>c.id)),last=new Map();
 for(const s of x.samples){
  if(typeof s.playerId!=="string"||!s.playerId||!Number.isFinite(s.t)||s.t<=(last.get(s.playerId)??-Infinity)||!s.reference||!s.observations)throw Error("Invalid or non-monotonic sample");
  last.set(s.playerId,s.t);
  for(const [j,p] of Object.entries(s.reference))if(!B.names.includes(j)||!Array.isArray(p)||p.length!==3||!p.every(Number.isFinite))throw Error("Invalid reference joint");
  for(const [j,obs] of Object.entries(s.observations)){
   if(!B.names.includes(j)||!Array.isArray(obs)||obs.length>2||new Set(obs.map(o=>o.id)).size!==obs.length)throw Error("Invalid observation joint");
   for(const o of obs)if(!ids.has(o.id)||!Number.isFinite(o.u)||!Number.isFinite(o.v)||o.u<0||o.u>=1280||o.v<0||o.v>=800)throw Error("Invalid pixel observation");
   if(obs.length===2&&cams.find(c=>c.id===obs[0].id).side!==cams.find(c=>c.id===obs[1].id).side)throw Error("Cross-half pairing");
  }
 }
 if(!x.samples.some(s=>Object.keys(s.reference).length))throw Error("No reference points");
 return x;
}
function run(x){validate(x);return {schema:"shadow-evaluation-report/0.1",captureMode:x.captureMode,matchId:x.matchId,clockId:x.clockId,calibrationId:x.calibrationId,geometry:"nominal-2+2-only",warning:"Reference independence is declared by input, not verified here. Physical calibration/distortion are not supported by this nominal baseline.",...B.evaluate(x.samples)}}
module.exports={validate,run};
if(require.main===module){if(!process.argv[2])throw Error("Usage: node evaluate-reference.js reference.json");console.log(JSON.stringify(run(JSON.parse(fs.readFileSync(process.argv[2],"utf8"))),null,2))}
