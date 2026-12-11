const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const {ctx,project}=require('../real14/train-layout.js');
vm.runInContext(fs.readFileSync('real22/end.js','utf8'),ctx);
const trial=vm.runInContext('exampleReturn22',ctx);
const modes=['dead','first','legal','otherBall','missing','gap','serve','wrongSide','uncertain','correlatedReturn'];
const controls=modes.map(id=>({id,...trial(id)}));
for(const c of controls)console.log(c.id,c.status,c.decision,c.stereo,c.end.length,c.base.decision);
assert.equal(controls[0].decision?.winnerSide,1);assert.equal(controls[0].base.decision,null);
assert.ok(controls.slice(1).every(x=>x.decision===null));
const html=fs.readFileSync('SWOOSH-net-without-drop.html','utf8');
if(!html.includes('id="sw21Data"'))throw Error('Missing replay');
const input=JSON.parse(html.match(/<script type="application\/json" id="sw21Data">([^<]+)<\/script>/)[1]);
const focus=input.trials.find(t=>t.offset===input.offset).frames;
const review=vm.runInContext(`(frames)=>judgeReturn22(frames,makeSwoosh11(.12),{
 phase:'rally',since:195.5,receivingSide:-1,confirmed:true,ballId:'screening-only'
})`,ctx);
const replay=review(focus);assert.equal(replay.status,'no_terminal');
const detect=vm.runInContext('(frames)=>judgeReturn22(frames,makeSwoosh11(.12),null)',ctx);
const regular=require('../real12/replay.json').rows.filter(r=>r.modes['0.12'].tested).map(r=>[r.id,r.modes['0.12'].frames])
.concat(require('../real14/eval.json').rows.map(r=>[r.id,r.compare[25].packed]));
const prior=regular.map(([id,frames])=>{const r=detect(frames);return {id,prev:r.base.decision,new:r.decision,rest:r.end.length};});
assert.deepEqual(prior.filter(r=>r.prev).map(r=>r.id),[2]);
assert.ok(prior.every(r=>!r.new));
const rule=vm.runInContext(`proof=>{
 const rally={phase:'rally',confirmed:true,receivingSide:-1,ballId:'control',since:0};
 return resolveEnd22({rally,ends:[{confirmed:true,ballId:'control',side:-1,kind:proof,t:.2,readyAt:.4}],readyAt:.4});
}`,ctx);
assert.ok(['low-net','second-floor','dead-rest'].every(x=>rule(x).decision?.winnerSide===1));
assert.equal(rule('first-floor').decision,null);
fs.writeFileSync('real22/result.json',JSON.stringify({controls,focus,replay,prior}));
