const {ctx}=require('../packets-real10.js'),fs=require('fs'),vm=require('vm'),assert=require('node:assert/strict');
const cal=JSON.parse(fs.readFileSync('calibration.json')),reb=vm.runInContext('nativeRebuild10',ctx);
const d=JSON.parse(fs.readFileSync('track1.json')),win=d.rallies[1];
const raw=d.tracks.filter(f=>f.frame>=win.startframe&&f.frame<=win.endframe);
const frames=Array.from({length:win.endframe-win.startframe+1},(_,i)=>({t:(win.startframe+i)/50,observations:[]}));
const score=(r,fr=frames)=>ctx.window.SWOOSH.refereeObservationOnly(fr,[],{nativeTrack:reb(r,cal)});
const got=score(raw);
assert.equal(got.decision.winnerSide,1);assert.equal(got.decision.kind,'net');assert.equal(got.twoViewFrames,96);
assert.equal(score(raw.filter(r=>r.t<36.97)).decision,null);
assert.equal(score([]).decision,null);
assert.equal(score(raw.map(x=>({...x,a:[x.a[0]+300,x.a[1]]}))).decision,null);
for(const i of [0,2]){
 const d=JSON.parse(fs.readFileSync('track'+i+'.json'));
 assert.equal(score(d.tracks.filter(f=>f.frame>=win.startframe&&f.frame<=win.endframe)).decision,null);
}
console.log('Real image coordinates determine result; removing end / shifting image or synchronization abstains.');
