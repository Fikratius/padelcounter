'use strict';
const assert=require('node:assert/strict'),{projectFrame,optics,counter,update,finish}=require('./optical_recovery_full');
const api=optics(),cams=api.makeSwoosh14(.12,25),p=[5,14,.8];
const unknown=projectFrame(api,cams,p,null,1);assert.equal(unknown.legacy.length,0);assert(unknown.ideal.length>0);assert.deepEqual(unknown.partial,unknown.ideal);assert(!unknown.complete);
const stale=projectFrame(api,cams,p,{t:0,valid:true,players:[{xy:[5,12]}]},1);assert.equal(stale.knownPlayers,0);
const complete=projectFrame(api,cams,p,{t:1,valid:true,players:[{xy:[1,3]},{xy:[9,3]},{xy:[1,17]},{xy:[9,17]}]},1);assert(complete.complete);assert.deepEqual(complete.legacy,complete.partial);assert(complete.qualified.length<=complete.partial.length);
const blocked=projectFrame(api,cams,p,{t:1,valid:false,players:[{xy:[5,12]}]},1);assert(blocked.partial.length<blocked.ideal.length);
const c=counter();for(const n of [1,1,1,1,1,0,2])update(c,n);assert.equal(finish(c).framesInRuns5,5);assert.equal(c.stereo,1);console.log('OPTICAL_RECOVERY_CONTROLS PASS');
