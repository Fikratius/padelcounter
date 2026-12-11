const r=require('./results.json'), refs=require('./reference.json');
const a=r.filter(x=>x.native.decision);
const labeled=r.filter(x=>refs[x.id]?.winner);
const audited=labeled.map(x=>[x.id,refs[x.id].winner,x.native.decision?.winnerSide??null,refs[x.id].t??null]);
const totals={same:audited.filter(x=>x[1]===x[2]).length,wrong:audited.filter(x=>x[2]&&x[1]!==x[2]).length,abstained:audited.filter(x=>!x[2]).length};
console.log(JSON.stringify({n:r.length,sourceStereoCandidates:r.reduce((a,x)=>a+x.nativePoints,0),native:a.map(x=>[x.id,x.native.decision.kind,x.native.decision.winnerSide,x.native.decision.t,x.native.decision.readyAt]),virtual:r.filter(x=>x.virtual.mesh?.decision).map(x=>[x.id,x.virtual.mesh.decision.kind,x.virtual.mesh.decision.winnerSide]),audited,totals},null,2));
