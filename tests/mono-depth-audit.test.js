const {test}=require('node:test');const assert=require('node:assert/strict');const {auditMonoDepth}=require('../engine/vision/mono-depth-audit');
const p=(t,d,h=0,side=1)=>({t,d,h,v:0,side,ids:d==null?['m']:['a','b']});
test('bounded shadow interpolation preserves observations',()=>{const b=[p(0,7),p(.05,null),p(.1,6)];const r=auditMonoDepth(b);assert.equal(r.estimated,1);assert.equal(r.estimates[0].estimatedDepth,6.5);assert.equal(r.scoreEligible,false);assert.equal(b[1].d,null)});
test('reject long gaps, inconsistent bearings and side changes',()=>{for(const b of [[p(0,7),p(.1,null),p(.3,6)],[p(0,7),p(.05,null,.2),p(.1,6)],[p(0,7),p(.05,null,0,-1),p(.1,6)]])assert.equal(auditMonoDepth(b).estimated,0)});
