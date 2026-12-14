const assert=require("node:assert/strict"), C=require("./core.js");
const a=C.synthetic(),b=C.synthetic(true),p=C.sample(a,0),h=C.retarget(C.sample(b,0),p);
assert.equal(p.t,a.contact);assert.equal(C.sample(a,-1).t,a.frames[0].t);assert.equal(C.sample(a,1).t,a.frames.at(-1).t);
for(const [x,y] of C.bones){const length=f=>Math.hypot(...f.joints[x].xyz.map((v,i)=>v-f.joints[y].xyz[i]));assert.ok(Math.abs(length(h)-length(p))<1e-8,y)}
assert.ok(C.compare(p,p).every(m=>Math.abs(m.delta)<1e-9));
const low=JSON.parse(JSON.stringify(p));low.joints.re.q=.2;assert.equal(C.compare(low,h)[0].delta,null);
assert.throws(()=>C.validate({...a,contact:99}));assert.throws(()=>C.validate({...a,units:"px"}));
const bad=JSON.parse(JSON.stringify(a));bad.frames[1].t=bad.frames[0].t;assert.throws(()=>C.validate(bad));
console.log("Shadow Hero core checks passed");