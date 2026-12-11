const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const {ctx}=require('../real14/train-layout.js'),raw=require('../real12/replay.json').rows;
vm.runInContext(fs.readFileSync('real17/trace.js','utf8'),ctx);
const analyze=vm.runInContext('(frames)=>trace17(stereo11(frames,makeSwoosh11(.12)))',ctx);
const rows=raw.filter(r=>r.modes['0.12'].tested).map(r=>{
 const m=r.modes['0.12'], trace=analyze(m.frames);
 assert.deepEqual(Array.from(trace,x=>x.reason==='ballistic'?'Согласуется со свободным перелётом':'Разрыв между половинами'),m.verdict.handoffs.map(x=>x.label));
 return {id:r.id,vision:m.verdict.twoViewFrames,handoffs:trace,award:m.verdict.decision?.winnerSide??null,abstention:m.verdict.abstention};
});
const counts={};for(const r of rows)for(const h of r.handoffs)counts[h.reason]=(counts[h.reason]??0)+1;
const d={model:'2+2, .12 m, ±25°',windows:raw.length,tested:rows.length,counts,rows};
fs.writeFileSync('real17/data.json',JSON.stringify(d));console.log({counts,tested:rows.length,awards:rows.filter(x=>x.award!==null).length});
