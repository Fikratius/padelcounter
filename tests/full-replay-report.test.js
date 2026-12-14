const assert=require('node:assert/strict');
const fs=require('node:fs'),os=require('node:os'),path=require('node:path'),zlib=require('node:zlib');
const {replay}=require('../benchmark/source_vision/latest_mht_score');
(async()=>{const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'swoosh-report-'));try{
 fs.writeFileSync(path.join(tmp,'source-manifest.json'),JSON.stringify({frames:2,duration:.04,sourceDelay:0}));
 fs.writeFileSync(path.join(tmp,'source-and-virtual.jsonl.gz'),zlib.gzipSync([0,1].map(frame=>JSON.stringify({frame,t:frame*.02,modes:{}})).join('\n')+'\n'));
 fs.writeFileSync(path.join(tmp,'panasonic-players.jsonl.gz'),zlib.gzipSync(JSON.stringify({frame:0,t:0,players:[]})+'\n'));
 const out=path.join(tmp,'out');await replay(tmp,tmp,out);const r=JSON.parse(fs.readFileSync(path.join(out,'report.json')));
 assert.equal(r.frames,2);assert.equal(r.directVirtualRacketUnresolved,0);assert.equal(r.directVirtualTimelineCandidates,0);assert.equal(r.score,null);assert.equal(r.realScore,null);assert.equal(r.confirmedPoints,0);
 console.log('Full replay report regression passed');
 }finally{fs.rmSync(tmp,{recursive:true,force:true});}})().catch(e=>{console.error(e);process.exitCode=1;});
